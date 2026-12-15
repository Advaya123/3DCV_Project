"""PS1 Track B (garments): split an LHM Gaussian avatar into garment layers and a completed body layer.

Input: LHM-MINI canonical (T-pose) 3D Gaussians and the body orientation found in Stage 2 (baseline_cameras.json).
Per person:
 1. Multi-view semantic lifting. Render V = 20 views around the body (12 yaws at eye level, 4 from above,
    4 from below). A 2D clothes parser (SegFormer-B2 fine-tuned on ATR, 18 classes) gives per-pixel class
    probabilities S_v. Gaussian i is visible in view v if its centre projects into the silhouette and is not behind
    the rendered surface, z_i(v) <= D_v(u_i(v)) + tau. Its class distribution is the vote over the views that see it,
        p_i  propto  sum_v vis_i(v) S_v(u_i(v)).
    Never-visible Gaussians take the votes of their nearest labelled neighbours; then p is smoothed on the kNN graph
    of the Gaussian centres with colour-aware weights (3 steps of p_i <- (p_i + sum_j w_ij p_j) / (1 + sum_j w_ij),
    w_ij = exp(-||c_i - c_j||^2 / 2 sigma^2), sigma = median colour difference over graph edges), so labels do not
    leak across garment boundaries, which usually are colour edges.
    Layer of i = argmax of the summed class probabilities over {body, upper garment (upper-clothes, dress, scarf),
    lower garment (pants, skirt, belt)}. Stray pieces: connected components of each garment layer on the kNN graph
    that are smaller than 5 % of that garment's largest piece take the majority layer of their neighbours.
 2. Body completion under the garments. LHM has a single surface, so removing a garment leaves a hole. Each garment
    Gaussian g spawns a body Gaussian at x_g - delta * n_g (n_g: outward normal from local PCA, oriented towards the
    cameras that see g; delta = 0.8 % of body height, ~1.4 cm). Its colour is the harmonic extension of the visible
    skin colours on the kNN graph (discrete Laplace equation, skin Gaussians as Dirichlet data).
 3. Unseen garment texture. Garment Gaussians that no view sees (armpits, inner sleeves) get the harmonic extension
    of the seen colours of the same garment, replacing LHM's guess there.
 4. No cloth-body penetration. Signed distance of each garment centre to the body layer,
    s_g = (x_g - x_b) . n_b with b the nearest body Gaussian. Garment Gaussians with s_g < eps are pushed out along
    n_b to s_g = eps (up to 3 passes). Penetration rate = fraction with s_g < -tol (PS1 target: < 1 %).
Metrics: held-out-view garment IoU (the 3D layer rendered at 6 views that took no part in the vote, against the 2D
parser there, and against an independently trained parser, FASHN Human Parser (SegFormer-B4, own data), that takes
no part in labelling), penetration rate before / after the push, body coverage of the garment region without / with the
completion, and recomposition fidelity (PSNR / LPIPS of the layered avatar against the original, held-out views).
Ablations of step 1: votes from the front view only (as if only the input photo were parsed), no smoothing, plain
(colour-blind) smoothing, colour-aware smoothing without the stray-piece removal.
"""
import argparse, csv, json, os, sys, time, math
import numpy as np, cv2, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_raw, save_raw, to_render, look_at, intrinsics, knn_graph, render_torch, C0, dev

SEG_REPO = "mattmdjaga/segformer_b2_clothes"       # labelling parser (ATR)
EVAL_REPO = "fashn-ai/fashn-human-parser"          # independent scoring parser (FASHN's own data, 2:3 portrait input)
GROUP_CLASSES = {1: ["upper-clothes", "top", "dress", "scarf"], 2: ["pants", "skirt", "belt"]}   # "top" = FASHN name
VARIANTS = ["front_only", "no_smooth", "plain_smooth", "color_smooth", "ours"]
GROUP_NAME = {1: "upper", 2: "lower"}
SKIN = ["face", "left-arm", "right-arm", "left-leg", "right-leg"]
TRAIN_VIEWS = [(y, 0) for y in range(0, 360, 30)] + [(y, 30) for y in (0, 90, 180, 270)] \
              + [(y, -25) for y in (45, 135, 225, 315)]
HELD_VIEWS = [(y, 12) for y in (15, 75, 135, 195, 255, 315)]        # never used for voting
FRONT, BACK = 0, 6                                                   # TRAIN_VIEWS index of yaw 0 / yaw 180
PALETTE = np.array([[255, 255, 255], [128, 0, 128], [60, 40, 20], [0, 0, 0], [220, 40, 40], [255, 140, 0],
                    [40, 80, 220], [200, 0, 160], [120, 120, 0], [90, 90, 90], [90, 90, 90], [255, 205, 160],
                    [240, 180, 140], [240, 180, 140], [230, 170, 130], [230, 170, 130], [0, 160, 160],
                    [0, 200, 80]], np.float32) / 255.0


# ----------------------------------------------------------------------------- rendering helpers
def raster(g, vms, f, W, colors=None, bg=1.0):
    """Render views (C,4,4). Returns rgb (C,W,W,3) composited on `bg`, expected depth (C,W,W), alpha (C,W,W)."""
    vm = torch.as_tensor(np.asarray(vms), dtype=torch.float32, device=g["means"].device)
    if vm.dim() == 2:
        vm = vm[None]
    C = vm.shape[0]
    K = torch.as_tensor(intrinsics(f, W, W), device=vm.device)[None].expand(C, 3, 3).contiguous()
    col = (g["colors"] if colors is None else colors).contiguous()
    if g["means"].is_cuda:
        from gsplat import rasterization
        out, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], col, vm, K, W, W,
                                      render_mode="RGB+ED")
        return (out[..., :3] + (1 - alpha) * bg).clamp(0, 1), out[..., 3], alpha[..., 0]
    gg = dict(g, colors=col)                                         # CPU reference path (local tests only)
    r1, d = render_torch(gg, vm, K, W, W, torch.ones(C, 3), depth=True)
    r0 = render_torch(gg, vm, K, W, W, torch.zeros(C, 3))
    a = (1 - (r1 - r0).mean(-1)).clamp(0, 1)
    return (r0 + (1 - a[..., None]) * bg).clamp(0, 1), d, a


def sub_g(g, m):
    return {k: v[m] for k, v in g.items()}


def cat_g(*gs):
    return {k: torch.cat([x[k] for x in gs]) for k in gs[0]}


def body_cameras(xyz, cam, W):
    """Cameras on a sphere around the whole body. Returns make(views) -> (viewmats, eyes), f, body height, centre."""
    up = np.asarray(cam["up"], np.float64); fwd = np.asarray(cam["fwd"], np.float64); lat = np.cross(up, fwd)
    h = xyz @ up.astype(np.float32)
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    Hb = float(hi - lo)
    bc = np.median(xyz, 0).astype(np.float64)
    bc = bc + ((lo + hi) / 2 - bc @ up) * up
    f = 870.0 * W / 512; D = 2.0 * Hb

    def make(views):
        vms, eyes = [], []
        for yaw, pitch in views:
            y, p = np.deg2rad(yaw), np.deg2rad(pitch)
            d = np.cos(p) * (np.cos(y) * fwd + np.sin(y) * lat) + np.sin(p) * up
            eye = bc + D * d
            vms.append(look_at(eye, bc, up)); eyes.append(eye)
        return np.stack(vms), np.stack(eyes).astype(np.float32)
    return make, f, Hb, bc, up


def visibility(x, vms, f, W, depth, alpha, tau):
    """Per view: which Gaussian centres are on the visible surface, and their pixel (row, col)."""
    V, N = vms.shape[0], x.shape[0]
    vm = torch.as_tensor(vms, dtype=torch.float32, device=x.device)
    Xc = torch.einsum("vij,nj->vni", vm[:, :3, :3], x) + vm[:, None, :3, 3]
    z = Xc[..., 2]; zs = z.clamp(min=1e-6)
    j = (f * Xc[..., 0] / zs + W / 2).floor().long(); i = (f * Xc[..., 1] / zs + W / 2).floor().long()
    inside = (z > 1e-3) & (j >= 0) & (j < W) & (i >= 0) & (i < W)
    ic, jc = i.clamp(0, W - 1), j.clamp(0, W - 1)
    vv = torch.arange(V, device=x.device)[:, None].expand(V, N)
    vis = inside & (alpha[vv, ic, jc] > 0.5) & (z <= depth[vv, ic, jc] + tau)
    return vis, ic, jc


# ----------------------------------------------------------------------------- 2D clothes parser
class Segmenter:
    """SegFormer human parser. portrait=True (FASHN): the model was trained on 2:3 portrait photos resized to 384x576,
    so the square render is padded with its white background to 2:3 (no stretching) and area-resized."""
    def __init__(self, cache, repo=SEG_REPO, portrait=False):
        from transformers import SegformerForSemanticSegmentation
        self.portrait = portrait
        self.m = SegformerForSemanticSegmentation.from_pretrained(repo, cache_dir=cache).to(dev).eval()
        self.names = [self.m.config.id2label[i].lower() for i in range(len(self.m.config.id2label))]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def probs(self, rgb):
        """rgb (B,H,W,3) in [0,1] -> class probabilities (B,C,H,W)."""
        B, H, W, _ = rgb.shape
        x = rgb.permute(0, 3, 1, 2)
        if self.portrait:
            Hp = max(H, int(round(1.5 * W))); top = (Hp - H) // 2
            x = F.pad(x, (0, 0, top, Hp - H - top), value=1.0)
            x = F.interpolate(x, size=(576, 384), mode="area")
            lg = self.m(pixel_values=(x - self.mean) / self.std).logits
            return F.interpolate(lg, size=(Hp, W), mode="bilinear", align_corners=False)[:, :, top:top + H].softmax(1)
        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False, antialias=True)
        lg = self.m(pixel_values=(x - self.mean) / self.std).logits
        return F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False).softmax(1)


class StubSegmenter:
    """Local CPU tests only: classes from image rows (head / torso / legs), no network."""
    ATR = ["background", "hat", "hair", "sunglasses", "upper-clothes", "skirt", "pants", "dress", "belt",
           "left-shoe", "right-shoe", "face", "left-leg", "right-leg", "left-arm", "right-arm", "bag", "scarf"]
    FASHN = ["background", "face", "hair", "top", "dress", "skirt", "pants", "belt", "bag", "hat", "scarf", "glasses",
             "arms", "hands", "legs", "feet", "torso", "jewelry"]

    def __init__(self, fashn=False, cuts=(0.25, 0.42, 0.62)):
        self.names = self.FASHN if fashn else self.ATR; self.cuts = cuts
        n = self.names.index
        self.ids = [n("face"), n("top" if fashn else "upper-clothes"), n("pants"), n("legs" if fashn else "left-leg")]

    def probs(self, rgb):
        B, H, W, _ = rgb.shape
        rows = torch.arange(H, dtype=torch.float32)[:, None].expand(H, W) / H
        lab = torch.full((H, W), self.ids[3], dtype=torch.long)
        lab[rows < self.cuts[2]] = self.ids[2]; lab[rows < self.cuts[1]] = self.ids[1]; lab[rows < self.cuts[0]] = self.ids[0]
        return F.one_hot(lab, len(self.names)).permute(2, 0, 1).float()[None].expand(B, -1, -1, -1)


# ----------------------------------------------------------------------------- geometry on the Gaussian graph
def fill_and_smooth(votes, nbr, smooth, w=None):
    """Normalised class distributions: unlabelled Gaussians inherit neighbours' votes, then `smooth` graph steps
    (uniform weights, or edge weights w (N,k), e.g. colour similarity)."""
    P = votes.clone()
    known = P.sum(1) > 0
    for _ in range(200):
        if bool(known.all()):
            break
        agg = P[nbr].sum(1)
        new = (~known) & (agg.sum(1) > 0)
        if not bool(new.any()):
            break
        P[new] = agg[new]; known |= new
    P = P / P.sum(1, keepdim=True).clamp(min=1e-9)
    for _ in range(smooth):
        if w is None:
            P = (P + P[nbr].sum(1)) / (nbr.shape[1] + 1)
        else:
            P = (P + (w[..., None] * P[nbr]).sum(1)) / (1 + w.sum(1, keepdim=True))
    return P


def color_weights(c, nbr):
    """w_ij = exp(-||c_i - c_j||^2 / (2 sigma^2)), sigma = median colour difference over the graph's edges."""
    d = (c[:, None, :] - c[nbr]).norm(dim=-1)
    sig = d.median().clamp(min=1e-3)
    return torch.exp(-0.5 * (d / sig) ** 2)


def remove_strays(gr, nbr, min_frac=0.05, min_abs=30):
    """Connected components of each garment layer on the kNN graph (edges between same-layer neighbours). Pieces
    smaller than min_frac of that garment's largest piece (or min_abs Gaussians) take the majority layer of their
    neighbours outside the piece. Returns new layer ids and the number of pieces reassigned."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = gr.cpu().numpy(); nb = nbr.cpu().numpy(); N, k = nb.shape
    src = np.repeat(np.arange(N), k); dst = nb.reshape(-1)
    same = (g[src] == g[dst]) & (g[src] > 0)
    A = coo_matrix((np.ones(int(same.sum())), (src[same], dst[same])), shape=(N, N))
    _, comp = connected_components(A, directed=False)
    out = g.copy(); n_moved = 0
    for lab in (1, 2):
        cs = np.unique(comp[g == lab])
        if len(cs) < 2:
            continue
        sizes = np.array([(comp == c).sum() for c in cs])
        thr = max(min_abs, min_frac * sizes.max())
        for c, sz in zip(cs, sizes):
            if sz >= thr:
                continue
            idx = np.where(comp == c)[0]
            nbl = g[nb[idx].reshape(-1)]
            nbl = nbl[~np.isin(nb[idx].reshape(-1), idx)]
            out[idx] = np.bincount(nbl, minlength=3).argmax() if len(nbl) else 0
            n_moved += 1
    return torch.as_tensor(out, device=gr.device), n_moved


def to_groups(P, gid):
    """Class distributions (N,C) -> layer id 0 body / 1 upper garment / 2 lower garment."""
    s = [P[:, gid[1]].sum(1), P[:, gid[2]].sum(1)]
    body = 1 - s[0] - s[1]
    return torch.stack([body, s[0], s[1]], 1).argmax(1)


def pca_normals(x, vis, eyes, bc, up, k=16):
    """Outward normals: smallest PCA direction of the k nearest centres, oriented towards the cameras that see the
    Gaussian (majority); never-seen Gaussians point away from the vertical body axis."""
    nbr = knn_graph(x, k)
    P = x[nbr]; P = P - P.mean(1, keepdim=True)
    n = torch.linalg.eigh(P.transpose(1, 2) @ P)[1][..., 0]
    E = torch.as_tensor(eyes, device=x.device)
    s = (((E[:, None, :] - x[None]) * n[None]).sum(-1).sign() * vis.float()).sum(0)
    u = torch.as_tensor(up, dtype=torch.float32, device=x.device); c = torch.as_tensor(bc, dtype=torch.float32, device=x.device)
    r = x - c; r = r - (r @ u)[:, None] * u
    s = torch.where(s == 0, (n * r).sum(1), s).sign()
    s[s == 0] = 1
    return n * s[:, None]


def harmonic(src_x, src_c, tgt_x, init, k=8, iters=300):
    """Colours at tgt_x solving the graph Laplace equation with Dirichlet data (src_x, src_c); Jacobi iterations
    started from `init` (so regions far from any source settle at `init`)."""
    if len(tgt_x) == 0:
        return init.expand(0, 3)
    if len(src_x) < 3:
        return init.expand(len(tgt_x), 3).clone()
    pts = torch.cat([src_x, tgt_x]); nb = knn_graph(pts, k)
    ns = len(src_x)
    c = torch.cat([src_c, init.expand(len(tgt_x), 3)]).clone()
    for _ in range(iters):
        c[ns:] = c[nb[ns:]].mean(1)
    return c[ns:]


def nearest(a, b, chunk=1024):
    return torch.cat([torch.cdist(a[s:s + chunk], b, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                      for s in range(0, len(a), chunk)])


def signed_dist(xg, Bx, Bn):
    j = nearest(xg, Bx)
    return ((xg - Bx[j]) * Bn[j]).sum(1), j


# ----------------------------------------------------------------------------- per person
def process(s, cam, ply, seg, ev, lp, a, test=False):
    t0 = time.time()
    raw = load_raw(ply)
    if test and raw["xyz"].shape[0] > a.test_n:                        # local test: small random subset
        keep = np.random.default_rng(0).choice(raw["xyz"].shape[0], a.test_n, replace=False)
        raw = {k: v[keep] for k, v in raw.items()}
    g = to_render(raw); x = g["means"]; N = x.shape[0]; W = a.res
    make, f, Hb, bc, up = body_cameras(raw["xyz"], cam, W)
    tv = TRAIN_VIEWS if not test else TRAIN_VIEWS[:1] + [TRAIN_VIEWS[3]] + TRAIN_VIEWS[6:7] + [TRAIN_VIEWS[9]]
    hv = HELD_VIEWS if not test else HELD_VIEWS[:2]
    back = 6 if not test else 2
    vtr, etr = make(tv); vho, _ = make(hv)
    names = seg.names
    gid = {k: torch.tensor([names.index(c) for c in v if c in names], device=x.device) for k, v in GROUP_CLASSES.items()}
    skin_ids = torch.tensor([names.index(c) for c in SKIN if c in names], device=x.device)
    with torch.no_grad():
        rgb_tr, dep_tr, al_tr = raster(g, vtr, f, W)
        rgb_ho, _, al_ho = raster(g, vho, f, W)
        vis, ii, jj = visibility(x, vtr, f, W, dep_tr, al_tr, 0.01 * Hb)

        # 1. multi-view semantic lifting (and the front-view-only ablation)
        C = len(names)
        votes = torch.zeros(N, C, device=x.device); votes_front = torch.zeros(N, C, device=x.device)
        for v in range(len(tv)):
            pr = seg.probs(rgb_tr[v:v + 1])[0]
            m = vis[v]
            pv = pr[:, ii[v, m], jj[v, m]].T
            votes[m] += pv
            if v == FRONT:
                votes_front[m] += pv
        lab_ho = torch.cat([seg.probs(rgb_ho[v:v + 1]).argmax(1) for v in range(len(hv))])
        refs = {"": {gi: torch.isin(lab_ho, gid[gi]) & (al_ho > 0.5) for gi in (1, 2)}}
        if ev is not None:                                  # independent parser: scoring only, never labelling
            gid_ev = {k: torch.tensor([ev.names.index(c) for c in v if c in ev.names], device=x.device)
                      for k, v in GROUP_CLASSES.items()}
            lab_ev = torch.cat([ev.probs(rgb_ho[v:v + 1]).argmax(1) for v in range(len(hv))])
            refs["_indep"] = {gi: torch.isin(lab_ev, gid_ev[gi]) & (al_ho > 0.5) for gi in (1, 2)}
        nbr = knn_graph(x, 8)
        wcol = color_weights(g["colors"], nbr)
        P = {"front_only": fill_and_smooth(votes_front, nbr, 3), "no_smooth": fill_and_smooth(votes, nbr, 0),
             "plain_smooth": fill_and_smooth(votes, nbr, 3), "color_smooth": fill_and_smooth(votes, nbr, 3, wcol)}
        grp = {k: to_groups(p, gid) for k, p in P.items()}
        grp["ours"], n_strays = remove_strays(grp["color_smooth"], nbr)
        gr = grp["ours"]
        # per-Gaussian class, consistent with its layer: best class within the layer it was assigned to
        layer_of_class = torch.zeros(len(names), dtype=torch.long, device=x.device)
        layer_of_class[gid[1]] = 1; layer_of_class[gid[2]] = 2
        cls = P["color_smooth"].masked_fill(layer_of_class[None, :] != gr[:, None], -1.0).argmax(1)

        row = dict(image=s["name"], set=s.get("set", ""), n_gaussians=N,
                   frac_upper=float((gr == 1).float().mean()), frac_lower=float((gr == 2).float().mean()),
                   frac_never_seen=float((vis.sum(0) == 0).float().mean()),
                   strays_removed=n_strays, stray_gaussians_pct=100.0 * float((gr != grp["color_smooth"]).float().mean()))
        # held-out-view IoU of each garment layer against the labelling parser ("") and the independent one ("_indep")
        for k, gk in grp.items():
            col = torch.stack([(gk == 1).float(), (gk == 2).float(), torch.zeros(N, device=x.device)], 1)
            r, _, al = raster(g, vho, f, W, colors=col, bg=0.0)
            for gi in (1, 2):
                pred = (r[..., gi - 1] > 0.5 * al) & (al > 0.5)
                for sfx, ref in refs.items():
                    uni = int((pred | ref[gi]).sum())
                    row[f"iou_{GROUP_NAME[gi]}_{k}{sfx}"] = int((pred & ref[gi]).sum()) / uni if uni > 50 else float("nan")
        if "_indep" in refs:                                # agreement of the two 2D parsers: a ceiling for the IoU
            for gi in (1, 2):
                a1, a2 = refs[""][gi], refs["_indep"][gi]; uni = int((a1 | a2).sum())
                row[f"parser_agreement_{GROUP_NAME[gi]}"] = int((a1 & a2).sum()) / uni if uni > 50 else float("nan")

        gm = gr > 0
        if int(gm.sum()) < 30:
            raise RuntimeError("no garment found on this avatar")

        # 2. body completion under the garments
        n = pca_normals(x, vis, etr, bc, up)
        delta = a.delta * Hb
        xg, ng = x[gm], n[gm]
        xu = xg - delta * ng
        col0 = g["colors"]
        skin = torch.isin(cls, skin_ids) & ~gm
        skin_med = col0[skin].median(0).values if int(skin.sum()) >= 10 else torch.tensor([0.78, 0.6, 0.5], device=x.device)
        cu = harmonic(x[skin], col0[skin], xu, skin_med)
        U = dict(means=xu, quats=g["quats"][gm], scales=g["scales"][gm], opacities=g["opacities"][gm], colors=cu)

        # 3. unseen garment texture
        nvis = vis.sum(0)[gm]
        cg = col0[gm].clone(); gl = gr[gm]
        n_unseen = 0
        for gi in (1, 2):
            seen = (gl == gi) & (nvis > 0); unseen = (gl == gi) & (nvis == 0)
            n_unseen += int(unseen.sum())
            if bool(unseen.any()) and int(seen.sum()) >= 10:
                cg[unseen] = harmonic(xg[seen], cg[seen], xg[unseen], cg[seen].median(0).values)
        row["garment_unseen_pct"] = 100.0 * n_unseen / int(gm.sum())

        # 4. penetration: signed distance of garment centres to the body layer, then push out
        Bx = torch.cat([x[~gm], xu]); Bn = torch.cat([n[~gm], ng])
        tol, clear = a.tol * Hb, a.clear * Hb
        s0, _ = signed_dist(xg, Bx, Bn)
        xg2 = xg.clone(); push = torch.zeros(len(xg), device=x.device)
        for _ in range(3):
            sd, j = signed_dist(xg2, Bx, Bn)
            bad = sd < clear
            if not bool(bad.any()):
                break
            d = clear - sd[bad]
            xg2[bad] = xg2[bad] + d[:, None] * Bn[j[bad]]; push[bad] += d
        s1, _ = signed_dist(xg2, Bx, Bn)
        row.update(pen_before_pct=100.0 * float((s0 < -tol).float().mean()),
                   pen_after_pct=100.0 * float((s1 < -tol).float().mean()),
                   pushed_pct=100.0 * float((push > 0).float().mean()),
                   push_mean_mm=1000.0 * float(push[push > 0].mean()) if bool((push > 0).any()) else 0.0,
                   clearance_median_mm=1000.0 * float(s1.median()), body_height_m=Hb)
        G = dict(means=xg2, quats=g["quats"][gm], scales=g["scales"][gm], opacities=g["opacities"][gm], colors=cg)
        body_exposed = sub_g(g, ~gm)
        body = cat_g(body_exposed, U)
        layered = cat_g(body, G)

        # coverage of the garment region by the body layer, without / with the completion
        ind = torch.stack([gm.float()] * 3, 1)
        r, _, al = raster(g, vtr, f, W, colors=ind, bg=0.0)
        M = ((r[..., 0] > 0.5 * al) & (al > 0.5)).float()
        _, _, a_wo = raster(body_exposed, vtr, f, W)
        _, _, a_w = raster(body, vtr, f, W)
        row["coverage_without_pct"] = 100.0 * float((a_wo * M).sum() / M.sum().clamp(min=1))
        row["coverage_with_pct"] = 100.0 * float((a_w * M).sum() / M.sum().clamp(min=1))

        # recomposition fidelity at held-out views
        rgb_l, _, _ = raster(layered, vho, f, W)
        mse = float(((rgb_l - rgb_ho) ** 2).mean())
        row["recomp_psnr"] = 10 * math.log10(1.0 / max(mse, 1e-10))
        if lp is not None:
            t = lambda im: im.permute(0, 3, 1, 2) * 2 - 1
            row["recomp_lpips"] = float(lp(t(rgb_l), t(rgb_ho)).mean())
        row["time_s"] = round(time.time() - t0, 1)

        # ---- outputs: layer PLYs, panel figure, optional turntable
        name = s["name"]; od = f"{a.out}/layers/{name}"; os.makedirs(od, exist_ok=True)
        gm_np = gm.cpu().numpy(); gl_np = gl.cpu().numpy()

        def raw_of(gd, base):
            return dict(xyz=gd["means"].cpu().numpy(), f_dc=((gd["colors"] - 0.5) / C0).cpu().numpy(),
                        opacity=base["opacity"], scale=base["scale"], rot=base["rot"])
        rg = {k: v[gm_np] for k, v in raw.items()}
        rb = {k: v[~gm_np] for k, v in raw.items()}
        body_raw = {k: np.concatenate([rb[k], v]) for k, v in raw_of(U, rg).items()}
        save_raw(f"{od}/body_completed.ply", body_raw)
        gr_raw = raw_of(G, rg)
        for gi in (1, 2):
            if (gl_np == gi).sum() > 0:
                save_raw(f"{od}/garment_{GROUP_NAME[gi]}.ply", {k: v[gl_np == gi] for k, v in gr_raw.items()})
        np.save(f"{od}/labels.npy", cls.cpu().numpy().astype(np.uint8))
        np.savez_compressed(f"{od}/groups.npz", **{k: v.cpu().numpy().astype(np.uint8) for k, v in grp.items()})

        pal = torch.as_tensor(PALETTE[:C], device=x.device)
        recol = G["colors"].clone(); recol[gl == 1] = recol[gl == 1][:, [2, 0, 1]]
        recol[gl == 2] = 1 - 0.6 * recol[gl == 2]
        views2 = vtr[[FRONT, back]]
        tiles = [rgb_tr[[FRONT, back]], raster(g, views2, f, W, colors=pal[cls])[0], raster(body, views2, f, W)[0],
                 raster(G, views2, f, W)[0], raster(cat_g(body, dict(G, colors=recol)), views2, f, W)[0]]
        T = a.tile
        rows_img = []
        for vi in range(2):
            rows_img.append(np.hstack([cv2.resize((t[vi].cpu().numpy() * 255).astype(np.uint8), (T, T)) for t in tiles]))
        panel = cv2.cvtColor(np.vstack(rows_img), cv2.COLOR_RGB2BGR)
        os.makedirs(f"{a.out}/panels", exist_ok=True)
        cv2.imwrite(f"{a.out}/panels/{name}.jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if a.video:
            try:
                import imageio
                vs, _ = make([(y, 8) for y in range(0, 360, 15)])
                fr = [raster(gg, vs, f, W)[0] for gg in (g, body, G)]
                frames = [np.hstack([cv2.resize((fr[k][i].cpu().numpy() * 255).astype(np.uint8), (T, T)) for k in range(3)])
                          for i in range(len(vs))]
                os.makedirs(f"{a.out}/videos", exist_ok=True)
                imageio.mimsave(f"{a.out}/videos/{name}_layers.mp4", frames, fps=8)
            except Exception as e:
                print("video skipped:", e)
                if os.path.exists(f"{a.out}/videos/{name}_layers.mp4"):
                    os.remove(f"{a.out}/videos/{name}_layers.mp4")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply_dir", required=True); ap.add_argument("--cameras", required=True)
    ap.add_argument("--testset", default=None); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="baseline")
    ap.add_argument("--only", default=None); ap.add_argument("--res", type=int, default=768); ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--delta", type=float, default=0.008, help="under-layer depth, fraction of body height")
    ap.add_argument("--clear", type=float, default=0.002, help="clearance enforced by the push, fraction of height")
    ap.add_argument("--tol", type=float, default=0.001, help="penetration tolerance, fraction of height")
    ap.add_argument("--videos", type=int, default=3, help="turntable videos for the first N people")
    ap.add_argument("--cache", default="/tmp/lhm/hf"); ap.add_argument("--stub_seg", action="store_true")
    ap.add_argument("--test_n", type=int, default=3000)
    ap.add_argument("--eval_repo", default=EVAL_REPO, help="independent scoring parser; 'none' to skip")
    a = ap.parse_args()
    test = a.stub_seg
    os.makedirs(a.out, exist_ok=True)
    seg = StubSegmenter() if test else Segmenter(a.cache)
    ev = None
    if a.eval_repo.lower() != "none":
        try:
            ev = StubSegmenter(fashn=True, cuts=(0.22, 0.45, 0.6)) if test else Segmenter(a.cache, a.eval_repo, portrait=True)
        except Exception as e:
            print("INDEPENDENT PARSER UNAVAILABLE (scoring with the labelling parser only):", e, flush=True)
    lp = None
    try:
        import lpips, contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    except Exception as e:
        print("LPIPS unavailable:", e)
    cams = json.load(open(a.cameras))
    meta = {r["name"]: r for r in csv.DictReader(open(a.testset))} if a.testset and os.path.exists(a.testset) else {}
    names = sorted(n for n in cams if os.path.exists(f"{a.ply_dir}/{n}.ply"))
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows, t_all = [], time.time()
    for k, nm in enumerate(names):
        s = dict(meta.get(nm, {}), name=nm)
        try:
            a.video = k < a.videos
            r = process(s, cams[nm], f"{a.ply_dir}/{nm}.ply", seg, ev, lp, a, test=test)
        except Exception:
            import traceback
            print(f"[{a.tag}] {nm}: FAILED\n{traceback.format_exc()}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        r["input"] = a.tag; rows.append(r)
        print(f"[{a.tag}] {nm}: {r['time_s']}s  upper {r['frac_upper']:.2f} lower {r['frac_lower']:.2f}  "
              f"IoU upper {r['iou_upper_ours']:.3f} (front-only {r['iou_upper_front_only']:.3f})  "
              f"indep. {r.get('iou_upper_ours_indep', float('nan')):.3f} (front-only {r.get('iou_upper_front_only_indep', float('nan')):.3f})  "
              f"strays {r['strays_removed']}  "
              f"pen {r['pen_before_pct']:.2f}% -> {r['pen_after_pct']:.2f}%  "
              f"coverage {r['coverage_without_pct']:.0f}% -> {r['coverage_with_pct']:.0f}%  PSNR {r['recomp_psnr']:.1f}",
              flush=True)
        keys = list(dict.fromkeys(k2 for rr in rows for k2 in rr))
        with open(f"{a.out}/{a.tag}_per_subject.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0
    print(f"[{a.tag}] {len(rows)}/{len(names)} people in {time.time() - t_all:.0f} s, peak GPU memory {peak:.0f} MiB",
          flush=True)


if __name__ == "__main__":
    main()

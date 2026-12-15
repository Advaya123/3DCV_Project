"""PS1 evaluation *with 3D ground truth* (Sec. 1.5): shared helpers.

  * scan I/O: textured OBJ (MGN digital wardrobe) and glTF/GLB (e.g. RenderPeople free scans), normalised to a
    common world frame: metres, +y up, feet at y = 0, person facing +z, centred on x = z = 0.
  * surfels: a scan is rendered by sampling it densely (area-uniform, extra density on the head) and splatting flat
    Gaussian discs with gsplat. Ground truth and predictions therefore go through the *same* rasteriser, camera
    model and depth definition, so image-space metrics (normals, PSNR, identity) compare like with like.
  * metrics: nearest-neighbour distances, similarity ICP (Umeyama), normals from depth, SSIM.
  * SMPL-X linear blend skinning (numpy model file, no extra package) to pose LHM's canonical avatar with LHM's
    own pose estimate (Multi-HMR).
"""
import os, math, glob, json
import numpy as np
import torch
import torch.nn.functional as tnf

from common import dev, look_at, intrinsics, C0, load_raw, to_render

LABELS = {0: "other", 1: "upper", 2: "lower", 3: "skin", 4: "hair", 5: "shoes"}
MGN_PALETTE = {(255, 85, 0): 1, (0, 85, 85): 2, (0, 0, 255): 3, (0, 255, 0): 4, (255, 0, 0): 5, (0, 0, 0): 0}
# Multi-HMR (inside LHM's PoseEstimator): image padded by 20 %, resized to 896, pinhole with 60 deg FoV.
# In the coordinates of the original (square) image of width W this is a pinhole with focal MHMR_F * W, so we render
# the inputs with exactly this focal: Multi-HMR's camera frame is then our input camera frame.
MHMR_F = (896 / (2 * math.tan(math.radians(30)))) * 1.2 / 896      # = 1.0392


# ----------------------------------------------------------------------------- mesh I/O
def load_obj(path):
    """Triangulated OBJ -> V (n,3), VT (m,2), FV (k,3), FT (k,3), mtllib name (or None)."""
    V, VT, FV, FT, mtl = [], [], [], [], None
    with open(path, errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append(line.split()[1:4])
            elif line.startswith("vt "):
                VT.append(line.split()[1:3])
            elif line.startswith("f "):
                tok = [t.split("/") for t in line.split()[1:]]
                for k in range(1, len(tok) - 1):
                    tri = (tok[0], tok[k], tok[k + 1])
                    FV.append([int(t[0]) for t in tri])
                    FT.append([int(t[1]) if len(t) > 1 and t[1] else 1 for t in tri])
            elif line.startswith("mtllib"):
                mtl = line.split(None, 1)[1].strip()
    V = np.asarray(V, np.float64)
    VT = np.asarray(VT, np.float64) if VT else np.full((1, 2), 0.5)
    FV = np.asarray(FV, np.int64); FT = np.asarray(FT, np.int64)
    FV = np.where(FV < 0, FV + len(V), FV - 1); FT = np.where(FT < 0, FT + len(VT), FT - 1)
    return V, VT, FV, FT.clip(0, len(VT) - 1), mtl


def _texture_for_obj(path, mtl):
    from PIL import Image
    d = os.path.dirname(path)
    if mtl and os.path.exists(os.path.join(d, mtl)):
        for line in open(os.path.join(d, mtl), errors="ignore"):
            if line.strip().lower().startswith("map_kd"):
                p = os.path.join(d, line.split(None, 1)[1].strip())
                if os.path.exists(p):
                    return Image.open(p).convert("RGB")
    imgs = [p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    stem = os.path.splitext(os.path.basename(path))[0]
    imgs.sort(key=lambda p: (not os.path.basename(p).startswith(stem), "tex" not in os.path.basename(p).lower(),
                             "seg" in os.path.basename(p).lower()))
    return Image.open(imgs[0]).convert("RGB") if imgs else None


def _atlas(parts, tile=2048):
    """parts: list of (uv (n,2) or None, PIL image or None, rgb fallback). One texture atlas: tiles side by side."""
    from PIL import Image
    n = len(parts)
    tile = 4096 if n == 1 else (tile if n == 2 else max(512, 4096 // n))   # 1 texture: keep face detail
    atlas = Image.new("RGB", (tile * n, tile), (128, 128, 128))
    uvs = []
    for i, (uv, img, rgb) in enumerate(parts):
        if img is not None and uv is not None:
            atlas.paste(img.convert("RGB").resize((tile, tile), Image.BILINEAR), (i * tile, 0))
            u = np.mod(uv, 1.0)
        else:
            atlas.paste(Image.new("RGB", (tile, tile), tuple(int(c) for c in rgb)), (i * tile, 0))
            u = np.full((0 if uv is None else len(uv), 2), 0.5)
        uvs.append(np.stack([(i + u[:, 0]) / n, u[:, 1]], 1) if len(u) else u)
    return atlas, uvs


def load_scan(path):
    """Any supported scan -> dict(V, F, UV (per face corner, (k,3,2)), tex PIL). Raw units / axes."""
    if path.lower().endswith(".obj"):
        V, VT, FV, FT, mtl = load_obj(path)
        tex = _texture_for_obj(path, mtl)
        if tex is None:
            from PIL import Image
            tex = Image.new("RGB", (8, 8), (170, 170, 170))
        return dict(V=V, F=FV, UV=VT[FT], tex=tex)
    import trimesh
    sc = trimesh.load(path, force="scene", process=False)
    items = []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        m = sc.geometry[gname]
        if not hasattr(m, "faces") or len(m.faces) == 0:
            continue
        items.append((m, trimesh.transform_points(np.asarray(m.vertices, np.float64), T)))
    # drop ground planes / shadow cards: flat AND tiny next to the body
    n_tot = sum(len(m.faces) for m, _ in items)
    keep = []
    for m, v in items:
        ext = v.max(0) - v.min(0)
        if len(items) > 1 and ext.min() < 0.01 * ext.max() and len(m.faces) < 0.01 * n_tot:
            print(f"load_scan: dropped flat auxiliary mesh ({len(m.faces)} faces) from {os.path.basename(path)}")
            continue
        keep.append((m, v))
    Vs, Fs, parts, off = [], [], [], 0
    for m, v in keep:
        vis = m.visual
        uv = getattr(vis, "uv", None)
        mat = getattr(vis, "material", None)
        img, rgb = None, (170, 170, 170)
        if mat is not None:
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            fac = getattr(mat, "baseColorFactor", None)
            if fac is not None:
                rgb = tuple(np.asarray(fac[:3], float) * (255 if np.max(fac[:3]) <= 1.0 else 1))
        elif hasattr(vis, "vertex_colors") and len(getattr(vis, "vertex_colors", [])):
            rgb = tuple(np.asarray(vis.vertex_colors)[:, :3].mean(0))
        Vs.append(v); Fs.append(np.asarray(m.faces) + off); off += len(v)
        parts.append((None if uv is None else np.asarray(uv, np.float64), img, rgb))
    atlas, uvs = _atlas(parts)
    UVv = np.concatenate([u if len(u) else np.full((len(v), 2), 0.5) for u, v in zip(uvs, Vs)])
    F_ = np.concatenate(Fs)
    return dict(V=np.concatenate(Vs), F=F_, UV=UVv[F_], tex=atlas)


def normalise(V, up_axis=None):
    """Raw vertices -> (V', info). Metres, +y up, feet at 0, x/z centred. Facing is fixed later (set_front)."""
    V = np.asarray(V, np.float64)
    ext = V.max(0) - V.min(0)
    ax = int(np.argmax(ext)) if up_axis is None else up_axis
    R = np.eye(3)
    if ax == 2:                                    # z-up -> y-up
        R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])
    elif ax == 0:                                  # x-up -> y-up
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    V = V @ R.T
    h = V[:, 1].max() - V[:, 1].min()
    s = 1.0
    while h * s > 3.0:                              # cm / mm exports
        s /= 10.0
    while h * s < 0.3:
        s *= 10.0
    V = V * s
    c = np.array([(V[:, 0].max() + V[:, 0].min()) / 2, V[:, 1].min(), (V[:, 2].max() + V[:, 2].min()) / 2])
    return V - c, dict(R=R.tolist(), scale=s, offset=c.tolist())


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


# ----------------------------------------------------------------------------- surface sampling and surfels
def face_normals(V, F):
    n = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    a = n.norm(dim=1)
    return n / a.clamp(min=1e-12)[:, None], 0.5 * a


def sample_surface(V, F, UV, tex, n, face_w=None, seed=0):
    """Area-uniform samples. V (n,3), F (k,3), UV (k,3,2) torch; tex (3,H,W) torch in [0,1] or None.
    Returns points, normals, colours (or None), face ids."""
    g = torch.Generator(device=V.device).manual_seed(seed)
    nrm, area = face_normals(V, F)
    p = area if face_w is None else area * face_w
    fid = torch.multinomial(p / p.sum(), n, replacement=True, generator=g)
    r1 = torch.rand(n, device=V.device, generator=g).sqrt(); r2 = torch.rand(n, device=V.device, generator=g)
    b = torch.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    pts = (V[F[fid]] * b[..., None]).sum(1)
    col = None
    if tex is not None:
        uv = (UV[fid] * b[..., None]).sum(1)
        grid = torch.stack([uv[:, 0] * 2 - 1, (1 - uv[:, 1]) * 2 - 1], 1)[None, None]
        col = tnf.grid_sample(tex[None], grid.float(), mode="bilinear", align_corners=False)[0, :, 0].T
    return pts.float(), nrm[fid].float(), col, fid


def rotmat_to_quat(R):
    """(N,3,3) -> (N,4) wxyz (robust branchless-ish version)."""
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.stack([1 + t, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                     1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    k = q.argmax(1)
    w = torch.empty_like(q)
    # four candidate formulas; pick the numerically best per row
    s0 = (q[:, 0].clamp(min=1e-12)).sqrt() * 2
    c0 = torch.stack([0.25 * s0, (m[:, 2, 1] - m[:, 1, 2]) / s0, (m[:, 0, 2] - m[:, 2, 0]) / s0, (m[:, 1, 0] - m[:, 0, 1]) / s0], 1)
    s1 = (q[:, 1].clamp(min=1e-12)).sqrt() * 2
    c1 = torch.stack([(m[:, 2, 1] - m[:, 1, 2]) / s1, 0.25 * s1, (m[:, 0, 1] + m[:, 1, 0]) / s1, (m[:, 0, 2] + m[:, 2, 0]) / s1], 1)
    s2 = (q[:, 2].clamp(min=1e-12)).sqrt() * 2
    c2 = torch.stack([(m[:, 0, 2] - m[:, 2, 0]) / s2, (m[:, 0, 1] + m[:, 1, 0]) / s2, 0.25 * s2, (m[:, 1, 2] + m[:, 2, 1]) / s2], 1)
    s3 = (q[:, 3].clamp(min=1e-12)).sqrt() * 2
    c3 = torch.stack([(m[:, 1, 0] - m[:, 0, 1]) / s3, (m[:, 0, 2] + m[:, 2, 0]) / s3, (m[:, 1, 2] + m[:, 2, 1]) / s3, 0.25 * s3], 1)
    for i, c in enumerate((c0, c1, c2, c3)):
        w[k == i] = c[k == i]
    return tnf.normalize(w, dim=1)


def quat_to_rotmat_t(q):
    q = tnf.normalize(q, dim=-1); w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


_CAP = tuple(int(v) for v in os.environ["GT_SURFELS"].split(",")) if os.environ.get("GT_SURFELS") else None  # local tests


def surfels(V, F, UV, tex, n_body=1_500_000, n_head=1_000_000, head_frac=0.16, seed=0):
    """Flat Gaussian discs covering the scan (activated dict, gsplat-ready). Extra density on the top `head_frac` of
    the body (the head close-ups are rendered at ~0.5 mm / pixel)."""
    if _CAP:
        n_body, n_head = min(n_body, _CAP[0]), min(n_head, _CAP[1])
    pts, nrm, col, fid = sample_surface(V, F, UV, tex, n_body, seed=seed)
    _, area = face_normals(V, F)
    A = float(area.sum())
    yc = V[F].mean(1)[:, 1]
    H = float(V[:, 1].max() - V[:, 1].min()); y0 = float(V[:, 1].min())
    hw = (yc > y0 + (1 - head_frac) * H).float()
    A_head = float((area * hw).sum())
    if n_head > 0 and A_head > 0:
        p2, n2, c2, _ = sample_surface(V, F, UV, tex, n_head, face_w=hw, seed=seed + 1)
        pts = torch.cat([pts, p2]); nrm = torch.cat([nrm, n2]); col = torch.cat([col, c2]) if col is not None else None
    in_head = pts[:, 1] > y0 + (1 - head_frac) * H
    dens = torch.where(in_head, torch.tensor(n_body / A + n_head / max(A_head, 1e-9), device=V.device),
                       torch.tensor(n_body / A, device=V.device))
    s = 0.75 / dens.sqrt()                                   # disc std ~ 0.75 x sample spacing
    a = torch.where(nrm[:, 0:1].abs() < 0.9, torch.tensor([[1.0, 0, 0]], device=V.device), torch.tensor([[0, 1.0, 0]], device=V.device))
    t1 = tnf.normalize(torch.cross(nrm, a.expand_as(nrm), dim=1), dim=1); t2 = torch.cross(nrm, t1, dim=1)
    R = torch.stack([t1, t2, nrm], 2)                        # columns: tangent, bitangent, normal
    scales = torch.stack([s, s, s * 0.05], 1)
    colors = col.clamp(0, 1) if col is not None else torch.full_like(pts, 0.7)
    return dict(means=pts, quats=rotmat_to_quat(R), scales=scales,
                opacities=torch.full((len(pts),), 0.995, device=V.device), colors=colors)


# ----------------------------------------------------------------------------- rendering
def render_full(g, viewmats, f, W, H=None, bg=1.0):
    """gsplat render returning rgb (C,H,W,3), alpha (C,H,W), expected depth (C,H,W)."""
    H = H or W
    vm = torch.as_tensor(np.asarray(viewmats), device=g["means"].device, dtype=torch.float32)
    if vm.dim() == 2:
        vm = vm[None]
    C = vm.shape[0]
    K = torch.as_tensor(intrinsics(f, W, H), device=vm.device)[None].expand(C, 3, 3).contiguous()
    if g["means"].is_cuda:
        from gsplat import rasterization
        out, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                      vm, K, W, H, render_mode="RGB+ED")
        a = alpha[..., 0]
        rgb = out[..., :3] + (1 - alpha) * bg
        return rgb.clamp(0, 1), a, out[..., 3]
    from common import render_torch                       # CPU reference (local tests only)
    rgb, dep = render_torch(g, vm, K, W, H, torch.full((C, 3), float(bg)), depth=True)
    gw = dict(g, colors=torch.ones_like(g["colors"]))
    a = render_torch(gw, vm, K, W, H, torch.zeros(C, 3))[..., 0]
    return rgb, a, dep


def normals_from_depth(depth, alpha, f, W, H=None, thr=0.9, erode=2):
    """Camera-space unit normals (C,H,W,3) from a depth map, and a validity mask (C,H,W)."""
    H = H or W
    C = depth.shape[0]
    ys, xs = torch.meshgrid(torch.arange(H, device=depth.device, dtype=torch.float32) + 0.5,
                            torch.arange(W, device=depth.device, dtype=torch.float32) + 0.5, indexing="ij")
    X = torch.stack([(xs - W / 2) / f * depth, (ys - H / 2) / f * depth, depth], -1)
    dx = X[:, 1:-1, 2:] - X[:, 1:-1, :-2]; dy = X[:, 2:, 1:-1] - X[:, :-2, 1:-1]
    n = tnf.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    n = tnf.pad(n.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
    m = (alpha > thr).float()
    if erode > 0:
        m = -tnf.max_pool2d(-m[:, None], 2 * erode + 1, 1, erode)[:, 0]
    # depth discontinuities
    dz = torch.zeros_like(depth)
    dz[:, 1:-1, 1:-1] = torch.maximum((depth[:, 1:-1, 2:] - depth[:, 1:-1, :-2]).abs(),
                                      (depth[:, 2:, 1:-1] - depth[:, :-2, 1:-1]).abs())
    m = m * (dz < 0.03).float()
    n = torch.where(n[..., 2:3] > 0, -n, n)                  # face the camera
    return n, m > 0.5


def ssim(a, b, win=11, sigma=1.5):
    """a, b: (C,H,W,3) in [0,1] -> per-image SSIM (C,)."""
    x = a.permute(0, 3, 1, 2); y = b.permute(0, 3, 1, 2)
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].expand(3, 1, win, win)
    f = lambda z: tnf.conv2d(z, k, padding=win // 2, groups=3)
    mx, my = f(x), f(y); sxx = f(x * x) - mx ** 2; syy = f(y * y) - my ** 2; sxy = f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean((1, 2, 3))


# ----------------------------------------------------------------------------- nearest neighbours / alignment
def nn_dist(a, b, chunk=1024):
    """For each point of a (N,3): distance to and index of the nearest point of b (M,3). GPU knn if available."""
    try:
        from pytorch3d.ops import knn_points
        r = knn_points(a[None].float(), b[None].float(), K=1)
        return r.dists[0, :, 0].clamp(min=0).sqrt(), r.idx[0, :, 0]
    except Exception:
        ds, js = [], []
        for s in range(0, len(a), chunk):
            d = torch.cdist(a[s:s + chunk], b)
            v, j = d.min(1); ds.append(v); js.append(j)
        return torch.cat(ds), torch.cat(js)


def knn(a, b, k):
    try:
        from pytorch3d.ops import knn_points
        r = knn_points(a[None].float(), b[None].float(), K=k)
        return r.dists[0].clamp(min=0).sqrt(), r.idx[0]
    except Exception:
        ds, js = [], []
        for s in range(0, len(a), 1024):
            d = torch.cdist(a[s:s + 1024], b)
            v, j = d.topk(k, dim=1, largest=False); ds.append(v); js.append(j)
        return torch.cat(ds), torch.cat(js)


def umeyama(src, dst, w=None, scale=True):
    """Weighted similarity dst ~ s R src + t (torch, (N,3))."""
    w = torch.ones(len(src), device=src.device) if w is None else w
    w = w / w.sum()
    ms = (w[:, None] * src).sum(0); md = (w[:, None] * dst).sum(0)
    S0 = src - ms; D0 = dst - md
    Cov = (D0 * w[:, None]).T @ S0
    U, Sv, Vt = torch.linalg.svd(Cov.double())
    Dm = torch.eye(3, dtype=torch.float64, device=src.device)
    Dm[2, 2] = torch.sign(torch.det(U @ Vt))
    R = (U @ Dm @ Vt).float()
    var = (w * (S0 ** 2).sum(1)).sum()
    s = float((Sv.float() * torch.diagonal(Dm).float()).sum() / var) if scale else 1.0
    t = md - s * R @ ms
    return s, R, t


def icp(src, dst, iters=30, scale=True, trim=0.8, s0=1.0, R0=None, t0=None, sub=20000, seed=0,
        sym=False, s_bounds=None):
    """Trimmed ICP (point-to-point), similarity or rigid. Returns s, R, t with dst ~ s R src + t.
    sym=True also pairs every (sub-sampled) dst point with its nearest transformed src point. One-way pairs let a
    similarity ICP shrink src onto a patch of dst (low residual, wrong answer); two-way pairs make src cover dst.
    s_bounds=(lo, hi) clamps the scale."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if len(src) > sub:
        src = src[torch.randperm(len(src), generator=g)[:sub].to(src.device)]
    dsub = dst[torch.randperm(len(dst), generator=g)[:sub].to(dst.device)] if (sym and len(dst) > sub) else dst
    R = torch.eye(3, device=src.device) if R0 is None else R0.clone()
    t = torch.zeros(3, device=src.device) if t0 is None else t0.clone()
    s = s0
    for it in range(iters):
        x = s * src @ R.T + t
        d, j = nn_dist(x, dst)
        keep = d <= torch.quantile(d, trim)
        S_, D_ = src[keep], dst[j[keep]]
        if sym:
            d2, i2 = nn_dist(dsub, x)
            k2 = d2 <= torch.quantile(d2, trim)
            S_, D_ = torch.cat([S_, src[i2[k2]]]), torch.cat([D_, dsub[k2]])
        s_, R_, _ = umeyama(S_, D_, scale=scale)
        if not scale:
            s_ = s0
        if s_bounds is not None:
            s_ = min(max(s_, s_bounds[0]), s_bounds[1])
        t_ = D_.mean(0) - s_ * R_ @ S_.mean(0)          # translation consistent with the (fixed / clamped) scale
        s, R, t = s_, R_, t_
    return s, R, t


def sym_dist(x, dst, dsub=None, q=0.85):
    """Symmetric trimmed mean distance (x -> dst and dst -> x), metres. Used to choose between ICP starts."""
    d1, _ = nn_dist(x, dst)
    d2, _ = nn_dist(dst if dsub is None else dsub, x)
    tm = lambda d: float(d[d <= torch.quantile(d, q)].mean())
    return 0.5 * (tm(d1) + tm(d2))


# ----------------------------------------------------------------------------- SMPL-X (numpy model, own LBS)
SMPLX_PARENTS_FALLBACK = None


class SMPLX:
    """Minimal SMPL-X: shape blend shapes + LBS (no pose correctives, no expressions)."""

    def __init__(self, path, device=dev):
        d = np.load(path, allow_pickle=False)        # numeric arrays only; object entries are never read
        t = lambda k: torch.as_tensor(np.asarray(d[k], np.float32), device=device)
        self.v_template = t("v_template"); self.shapedirs = t("shapedirs"); self.weights = t("weights")
        J = d["J_regressor"]
        J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
        self.J_regressor = torch.as_tensor(np.asarray(J, np.float32), device=device)
        kt = np.asarray(d["kintree_table"]).astype(np.int64)
        self.parents = kt[0].copy(); self.parents[0] = -1
        self.faces = np.asarray(d["f"]).astype(np.int64)
        self.nj = self.J_regressor.shape[0]
        self.path = path

    def shaped(self, betas):
        b = torch.as_tensor(np.asarray(betas, np.float32).reshape(-1), device=self.v_template.device)
        nb = min(len(b), self.shapedirs.shape[-1])
        v = self.v_template + (self.shapedirs[..., :nb] * b[:nb]).sum(-1)
        return v, self.J_regressor @ v

    def transforms(self, J, full_pose):
        """full_pose (nj,3) axis-angle -> relative transforms A (nj,4,4) and posed joints (nj,3)."""
        p = torch.as_tensor(np.asarray(full_pose, np.float32), device=J.device).reshape(-1, 3)
        th = p.norm(dim=1, keepdim=True).clamp(min=1e-8); k = p / th
        K = torch.zeros(len(p), 3, 3, device=J.device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
        K = K - K.transpose(1, 2)
        Rm = torch.eye(3, device=J.device) + torch.sin(th)[..., None] * K + (1 - torch.cos(th))[..., None] * (K @ K)
        G = [None] * self.nj
        for i in range(self.nj):
            L = torch.eye(4, device=J.device); L[:3, :3] = Rm[i]
            L[:3, 3] = J[i] - (J[self.parents[i]] if self.parents[i] >= 0 else 0)
            G[i] = L if self.parents[i] < 0 else G[self.parents[i]] @ L
        G = torch.stack(G)
        Jp = G[:, :3, 3].clone()
        A = G.clone(); A[:, :3, 3] = G[:, :3, 3] - (G[:, :3, :3] @ J[..., None])[..., 0]
        return A, Jp

    def lbs(self, x, w, A):
        """Points x (N,3) with skinning weights w (N,nj) -> posed points and blended 3x3 linear part."""
        T = torch.einsum("nj,jab->nab", w, A)
        y = (T[:, :3, :3] @ x[..., None])[..., 0] + T[:, :3, 3]
        return y, T[:, :3, :3]


def full_pose_from_mhmr(rotvec, nj=55, order="A"):
    """Multi-HMR rotvec (53,3) -> SMPL-X full pose (nj,3) [global, body21, jaw, leye, reye, lhand15, rhand15].
    order A: [global, body21, lhand15, rhand15, jaw]; B: [global, body21, jaw, lhand15, rhand15];
    C: already 55 in SMPL-X order."""
    r = np.asarray(rotvec, np.float32).reshape(-1, 3)
    P = np.zeros((nj, 3), np.float32)
    if order == "C" and len(r) >= 55:
        return r[:55]
    P[0] = r[0]; P[1:22] = r[1:22]
    if order == "A":
        P[25:40] = r[22:37]; P[40:55] = r[37:52]
        if len(r) > 52:
            P[22] = r[52]
    else:
        P[22] = r[22]; P[25:40] = r[23:38]; P[40:55] = r[38:53] if len(r) >= 53 else 0
    return P


def find_smplx_npz(roots):
    c = []
    for r in roots:
        c += glob.glob(os.path.join(r, "**", "SMPLX_NEUTRAL*.npz"), recursive=True)
        c += glob.glob(os.path.join(r, "**", "smplx", "*NEUTRAL*.npz"), recursive=True)
    return sorted(set(c), key=lambda p: ("2020" not in p, len(p)))

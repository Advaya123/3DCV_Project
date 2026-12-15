"""PS1 evaluation with 3D ground truth (Sec. 1.5): LHM baseline vs Track A refinement, plus Track B garment layers.

Protocol (per subject, identical for every method)
 1. Pose.  LHM outputs a canonical (T-pose) avatar. We pose it with LHM's *own* estimate of the photo's body pose
    (Multi-HMR, saved by pose_dump.py): canonical -> SMPL-X T-pose frame by rigid ICP, skinning weights from the 4
    nearest SMPL-X vertices, SMPL-X linear blend skinning. Multi-HMR's camera equals our input camera (same focal),
    so the posed avatar is placed in the scan's world frame through the known input camera.
 2. Align.  One similarity ICP (scale, rotation, translation; trimmed) of the *baseline* avatar to the scan; the same
    transform is applied to every method, so differences between methods are not alignment noise. (Monocular
    reconstructions have no metric scale, hence the scale; ICON/ECON-style evaluation.)
 3. Body metrics (ICON/ECON): Chamfer distance (mean of both directions), point-to-surface distance P2S (avatar ->
    scan), and normal error: depth-derived normal maps of avatar and scan at 4 views (0/90/180/270 deg), mean L2
    and angle where both are valid. Plus silhouette IoU, PSNR/SSIM/LPIPS at those views and at the input view.
 4. Head metrics (NoW-style): head region = points above the neck joint and within 15 cm of the head axis;
    per-method rigid+scale ICP of the avatar's head to the scan's head, then Chamfer / P2S in mm, and renders at
    11 head views (yaw -60..60, pitch +-20): PSNR/SSIM/LPIPS against the scan, and identity similarity to the
    scan's render at the same view (AdaFace IR-101 WebFace12M and insightface ArcFace R50 - neither used in training).
 5. Garments (Track B, scans with labels): every scan point takes the layer label of the nearest avatar Gaussian;
    IoU per garment against the scan's ground-truth labels, and Chamfer distance per garment. The same scores are
    repeated on the *hidden* part of the scan only (points the input camera does not see: behind the person, or
    occluded, by the scan's own depth map at the input view), where a layer must be inferred rather than read off.
 6. Colour speckle (no network): Stage 2b's speckle index (fine-scale chroma / luminance energy, CIELAB) of the
    aligned face tile at every head view where the scan's face is detected, for the avatar and for the scan itself.
"""
import os, sys, json, csv, math, time, argparse, glob, contextlib, io
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

from common import (dev, look_at, load_raw, to_render, face_app, biggest, load_cvlface, embed, crop_photo, to_bgr, CANDIDATES,
                    speckle_index)
from gt_common import (surfels, render_full, normals_from_depth, ssim, nn_dist, knn, icp, sym_dist, umeyama, SMPLX,
                       full_pose_from_mhmr, find_smplx_npz, quat_to_rotmat_t, rotmat_to_quat, sample_surface, LABELS)

HEAD_VIEWS = [(-60, 0), (-45, 0), (-30, 0), (-15, 0), (0, 0), (15, 0), (30, 0), (45, 0), (60, 0), (0, 20), (0, -20)]
BODY_YAWS = [0, 90, 180, 270]
HAND_J = list(range(25, 55))
INIT_ROTS = [np.eye(3), np.diag([-1.0, 1, -1]), np.diag([1.0, -1, -1]), np.diag([-1.0, -1, 1])]  # I, 180 deg about y/x/z


def rigid_apply(g, s, R, t):
    Rq = quat_to_rotmat_t(g["quats"])
    return dict(means=s * g["means"] @ R.T + t, quats=rotmat_to_quat(R[None] @ Rq), scales=g["scales"] * s,
                opacities=g["opacities"], colors=g["colors"])


def subset(g, m):
    return {k: v[m] for k, v in g.items()}


def psnr_masked(a, b, m):
    mse = ((a - b) ** 2).mean(-1)[m].mean() if m.any() else torch.tensor(float("nan"))
    return float(10 * torch.log10(1.0 / mse.clamp(min=1e-10)))


class Pose:
    """LHM canonical frame -> posed avatar in the scan's world frame (Multi-HMR pose, SMPL-X LBS, input camera)."""

    def __init__(self, mh, models, vm_in, cam_frame=None, log=print):
        b = mh.get("shape", mh.get("betas"))
        rv = mh.get("rotvec", mh.get("pose", mh.get("full_pose")))
        if b is None or rv is None:
            raise RuntimeError(f"Multi-HMR output lacks shape/rotvec: {list(mh)}")
        best = None
        for path in models:
            smx = SMPLX(path)
            vS, J = smx.shaped(b)
            body = smx.weights[:, HAND_J].sum(1) < 0.3
            for order in ("A", "B"):
                A, Jp = smx.transforms(J, full_pose_from_mhmr(rv, smx.nj, order))
                v, _ = smx.lbs(vS, smx.weights, A)
                if "v3d" in mh and np.asarray(mh["v3d"]).reshape(-1, 3).shape[0] == v.shape[0]:
                    v3 = torch.as_tensor(np.asarray(mh["v3d"], np.float32).reshape(-1, 3), device=dev)
                    off = (v3 - v)[body].mean(0)
                    err = float((v3 - v - off)[body].norm(dim=1).mean())
                else:
                    tr = mh.get("transl", np.zeros(3))
                    off = torch.as_tensor(np.asarray(tr, np.float32).reshape(-1)[:3], device=dev); err = float("nan")
                key = err if err == err else 1e9
                if best is None or key < best[0]:
                    best = (key, smx, order, A, Jp, vS, off, err)
            if best is not None and best[0] < 0.01:
                break
        _, self.smx, self.order, self.A, self.Jp, self.vT, self.off, self.fit_err = best
        log(f"    SMPL-X {os.path.basename(self.smx.path)}, rotvec order {self.order}: "
            f"|our LBS - Multi-HMR v3d| = {self.fit_err * 1000:.1f} mm")
        vm = torch.as_tensor(np.asarray(vm_in, np.float32), device=dev)
        self.Rc, self.tc = vm[:3, :3], vm[:3, 3]
        self.cam_frame = cam_frame
        self.canon = None

    def fit_canonical(self, xyz, log=print):
        """Rigid ICP of LHM's canonical Gaussians onto the SMPL-X T-pose (same betas), two-way correspondences.
        Rigid on purpose: LHM builds its canonical avatar in SMPL-X space from the same betas, so the scale is 1 by
        construction. (A free-scale, one-way ICP can shrink the avatar onto a patch of the template: v1 of this script
        did that for 12/24 people, scale ~0.24.)"""
        x = torch.as_tensor(xyz, device=dev)
        g = torch.Generator(device="cpu").manual_seed(0)
        xs = x[torch.randperm(len(x), generator=g)[:30000].to(dev)] if len(x) > 30000 else x
        cands = ([(tuple(self.cam_frame[0]), tuple(self.cam_frame[1]))] if self.cam_frame else []) + list(CANDIDATES)
        best = None
        for up, fwd in cands:
            up_, fwd_ = np.array(up, np.float32), np.array(fwd, np.float32)
            R0 = torch.as_tensor(np.stack([np.cross(up_, fwd_), up_, fwd_]), device=dev)
            t0 = self.vT.mean(0) - R0 @ x.mean(0)
            s, R, t = icp(x, self.vT, iters=30, scale=False, trim=0.8, s0=1.0, R0=R0, t0=t0, sym=True)
            y = xs @ R.T + t
            d1, _ = nn_dist(y, self.vT); d2, _ = nn_dist(self.vT, y)
            sc = 0.5 * float(d1.median() + d2.median())
            # the first start is the known frame (LHM's canonical frame is SMPL-X's): others must beat it clearly
            if best is None or sc < best[0] * (0.75 if best[4] == 0 else 1.0):
                best = (sc, 1.0, R, t, len(cands) if best is not None else 0)
        self.canon = best[1:4]
        log(f"    canonical -> SMPL-X T-pose (rigid): median two-way distance {best[0] * 1000:.1f} mm")
        return best[0]

    def __call__(self, raw):
        g = to_render(raw)
        s1, R1, t1 = self.canon
        x = s1 * g["means"] @ R1.T + t1
        d, j = knn(x, self.vT, 4)
        w = 1.0 / (d + 1e-4); w = w / w.sum(1, keepdim=True)
        Wt = (w[..., None] * self.smx.weights[j]).sum(1)
        y, M = self.smx.lbs(x, Wt, self.A)
        U, _, Vh = torch.linalg.svd(M)
        Rl = U @ Vh
        neg = torch.det(Rl) < 0
        if neg.any():
            U[neg, :, -1] *= -1; Rl = U @ Vh
        yw = (y + self.off - self.tc) @ self.Rc                       # camera -> world
        Rtot = self.Rc.T[None] @ Rl @ R1[None] @ quat_to_rotmat_t(g["quats"])
        return dict(means=yw, quats=rotmat_to_quat(Rtot), scales=g["scales"] * s1, opacities=g["opacities"],
                    colors=g["colors"]), Wt

    def joints_world(self):
        return (self.Jp + self.off - self.tc) @ self.Rc


def head_select(P, neck, head):
    above = P[:, 1] > neck[1] + 0.25 * (head[1] - neck[1])
    hor = (P[:, [0, 2]] - head[[0, 2]]).norm(dim=1) < 0.15
    return above & hor & ((P - head).norm(dim=1) < 0.32)


def head_cams(center, dist=0.6):
    out = []
    for y, p in HEAD_VIEWS:
        yr, pr = math.radians(y), math.radians(p)
        d = np.array([math.cos(pr) * math.sin(yr), math.sin(pr), math.cos(pr) * math.cos(yr)])
        out.append(look_at(center + dist * d, center, (0, 1, 0)))
    return np.stack(out)


def body_cams(Hb, dist=3.0):
    c = np.array([0, Hb / 2, 0.0])
    return np.stack([look_at(c + dist * np.array([math.sin(math.radians(y)), 0, math.cos(math.radians(y))]), c, (0, 1, 0))
                     for y in BODY_YAWS])


def tile(img, size):
    return cv2.resize(to_bgr(img), (size, size), interpolation=cv2.INTER_AREA)


def speckle_of(bgr, kps):
    """Stage 2b's speckle index of the aligned face (112 px crop resized to 160 px, as in eval_identity.py)."""
    t = cv2.resize(cv2.cvtColor((crop_photo(bgr, kps) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (160, 160))
    return speckle_index(t)[0]


def visible_from(P, viewmat, f, W, res=None, tol=0.02):
    """Points P (N,3) of a densely sampled surface that a camera sees (OpenCV; focal f for a W x W image, principal
    point at the centre): z-buffer of the points themselves at res x res, a point is visible if it is within tol (m)
    of the nearest surface along its pixel's ray. Independent of the renderer."""
    res = res or int(min(256, max(48, (len(P) / 6) ** 0.5)))        # ~256 px for 400k points; coarser if sparse
    vm = torch.as_tensor(np.asarray(viewmat), dtype=torch.float32, device=P.device)
    Xc = P @ vm[:3, :3].T + vm[:3, 3]
    z = Xc[:, 2]; fr = f * res / W
    u = (fr * Xc[:, 0] / z.clamp(min=1e-6) + res / 2).floor().long()
    v = (fr * Xc[:, 1] / z.clamp(min=1e-6) + res / 2).floor().long()
    ok = (z > 0) & (u >= 0) & (u < res) & (v >= 0) & (v < res)
    key = (v * res + u).clamp(0, res * res - 1)
    zbuf = torch.full((res * res,), float("inf"), device=P.device)
    zbuf.scatter_reduce_(0, key[ok], z[ok], reduce="amin")
    return ok & (z <= zbuf[key] + tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True); ap.add_argument("--testset", required=True)
    ap.add_argument("--mhmr_dir", required=True); ap.add_argument("--methods", required=True,
                                                                  help="name=ply_dir,... (first = reference for alignment)")
    ap.add_argument("--smplx_roots", default="/tmp/lhm/LHM/pretrained_models/human_model_files")
    ap.add_argument("--cameras", default=None); ap.add_argument("--trackb_dir", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1"); ap.add_argument("--only", default=None)
    ap.add_argument("--cache", default="/tmp/lhm/face_models"); ap.add_argument("--ins_root", default="/tmp/lhm/insightface")
    ap.add_argument("--n_gt", type=int, default=400_000); ap.add_argument("--n_body", type=int, default=1_500_000)
    ap.add_argument("--n_head", type=int, default=1_000_000); ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--strips", type=int, default=6, help="qualitative strips for the first N subjects of the shard")
    ap.add_argument("--no_faces", action="store_true", help="skip identity scoring (local tests)")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/strips", exist_ok=True); os.makedirs(f"{a.out}/align", exist_ok=True)
    W = a.res
    methods = [tuple(m.split("=", 1)) for m in a.methods.split(",")]
    models = find_smplx_npz(a.smplx_roots.split(","))
    if not models:
        for r in a.smplx_roots.split(","):
            print("\n".join(sorted(glob.glob(f"{r}/**/*", recursive=True))[:80]))
        raise SystemExit(f"NO SMPL-X .npz FOUND under {a.smplx_roots} - see the listing above")
    print("SMPL-X candidates:", [os.path.basename(m) for m in models][:4])
    cams = json.load(open(a.cameras)) if a.cameras and os.path.exists(a.cameras) else {}

    app = ada = rec = None
    if not a.no_faces:
        with contextlib.redirect_stdout(io.StringIO()):
            app = face_app(a.ins_root)
            ada = load_cvlface("minchul/cvlface_adaface_ir101_webface12m", a.cache)
        rec = app.models.get("recognition")
        from insightface.app.common import Face
    try:
        import lpips
        with contextlib.redirect_stdout(io.StringIO()):
            lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    except Exception as e:
        print("LPIPS unavailable:", e); lp = None

    def lpips_of(x, y):
        if lp is None:
            return [float("nan")] * len(x)
        with torch.no_grad():
            return lp(x.permute(0, 3, 1, 2) * 2 - 1, y.permute(0, 3, 1, 2) * 2 - 1).flatten().tolist()

    def ada_vec(crop):
        with torch.no_grad():
            return embed(ada, torch.tensor(crop, device=dev).permute(2, 0, 1)[None])[0].cpu().numpy()

    def arc_vec(bgr, kps):
        if rec is None:
            return None
        e = rec.get(bgr, Face(kps=np.asarray(kps, np.float32)))
        return e / max(np.linalg.norm(e), 1e-8)

    subjects = list(csv.DictReader(open(a.testset)))
    if a.only:
        subjects = [s for s in subjects if s["name"] in a.only.split(",")]
    k, n = (int(v) for v in a.shard.split("/"))
    subjects = subjects[k::n]
    files = {t: f"{a.out}/{t}_shard{k}.csv" for t in ("body", "head", "head_views", "garments")}
    writers = {}

    def write(t, row):
        new = t not in writers
        if new:
            fh = open(files[t], "w", newline=""); writers[t] = (fh, csv.DictWriter(fh, fieldnames=list(row)))
            writers[t][1].writeheader()
        writers[t][1].writerow(row); writers[t][0].flush()

    t_all = time.time(); n_done = 0
    for si, s in enumerate(subjects):
        name = s["name"]; t0 = time.time()
        try:
            gd = f"{a.gt_dir}/{name}"
            if not os.path.exists(f"{a.mhmr_dir}/{name}.npz"):
                print(name, ": no Multi-HMR estimate, skipped"); continue
            ref_ply = f"{methods[0][1]}/{name}.ply"
            if not os.path.exists(ref_ply):
                print(name, ": no baseline .ply, skipped"); continue
            meta = json.load(open(f"{gd}/meta.json")); Hb = meta["height"]
            mesh = np.load(f"{gd}/mesh.npz", allow_pickle=False)
            V = torch.as_tensor(mesh["V"], device=dev); Fc = torch.as_tensor(mesh["F"].astype(np.int64), device=dev)
            UV = torch.as_tensor(mesh["UV"], device=dev)
            tex = torch.as_tensor(np.asarray(Image.open(f"{gd}/tex.jpg").convert("RGB"), np.float32) / 255.0,
                                  device=dev).permute(2, 0, 1).contiguous()
            Pg, _, _, _ = sample_surface(V, Fc, None, None, a.n_gt, seed=1)
            G_gt = surfels(V, Fc, UV, tex, a.n_body, a.n_head)
            print(f"[{si + 1}/{len(subjects)}] {name} ({s['set']}): scan {len(mesh['V'])} verts, height {Hb:.2f} m", flush=True)

            mh = dict(np.load(f"{a.mhmr_dir}/{name}.npz", allow_pickle=False))
            fr = cams.get(name)
            pose = Pose(mh, models, meta["cam"]["viewmat"], (fr["up"], fr["fwd"]) if fr else None)
            raw0 = load_raw(ref_ply)
            canon_err = pose.fit_canonical(raw0["xyz"][torch.sigmoid(torch.as_tensor(raw0["opacity"][:, 0])).numpy() > 0.1])

            # ---- posed avatars; one body alignment (from the reference method) for all
            posed = {}
            for mname, mdir in methods:
                p = f"{mdir}/{name}.ply"
                if os.path.exists(p):
                    posed[mname] = pose(load_raw(p))[0]
            G0 = posed[methods[0][0]]
            x0 = G0["means"][G0["opacities"] > 0.1]
            # multi-start similarity ICP with two-way pairs and scale in [0.8, 1.25] (avatar and scan are both metric);
            # start 0 = the camera mapping itself, then centroid-matched starts; pick the lowest symmetric distance
            gq = torch.Generator(device="cpu").manual_seed(0)
            x0s = x0[torch.randperm(len(x0), generator=gq)[:40000].to(dev)] if len(x0) > 40000 else x0
            Pgs = Pg[torch.randperm(len(Pg), generator=gq)[:40000].to(dev)]
            c0 = x0.mean(0)
            starts = [(torch.eye(3, device=dev), torch.zeros(3, device=dev))]
            for Ri in INIT_ROTS:
                Ri = torch.as_tensor(Ri, device=dev, dtype=torch.float32)
                starts.append((Ri, Pg.mean(0) - Ri @ c0))
            best = None
            for Ri, ti in starts:
                s_, R_, t_ = icp(x0, Pg, iters=60, scale=True, trim=0.85, R0=Ri, t0=ti, sym=True, s_bounds=(0.8, 1.25))
                r_ = sym_dist(s_ * x0s @ R_.T + t_, Pg, Pgs)
                if best is None or r_ < best[0]:
                    best = (r_, s_, R_, t_)
            align_sym, sb, Rb, tb = best
            d_al, _ = nn_dist(sb * x0 @ Rb.T + tb, Pg)
            align_rms = float(d_al.pow(2).mean().sqrt())
            if align_sym > 0.05 or not (0.8 < sb < 1.25):
                print(f"    WARNING: body alignment looks poor (two-way {align_sym * 100:.1f} cm, scale {sb:.3f})", flush=True)
            for mname in posed:
                posed[mname] = rigid_apply(posed[mname], sb, Rb, tb)
            Jw = sb * pose.joints_world() @ Rb.T + tb
            neck, headj = Jw[12], Jw[15]
            json.dump(dict(scale=sb, R=Rb.tolist(), t=tb.tolist(), align_rms=align_rms, align_sym_cm=align_sym * 100, smplx=os.path.basename(pose.smx.path),
                           order=pose.order, mhmr_fit_mm=pose.fit_err * 1000, canon_median_mm=canon_err * 1000),
                      open(f"{a.out}/align/{name}.json", "w"))

            # ---- ground-truth renders (once)
            bc = body_cams(Hb); fb = 0.8 * W * 3.0 / Hb
            with torch.no_grad():
                rgb_gb, a_gb, d_gb = render_full(G_gt, bc, fb, W)
                n_gb, m_gb = normals_from_depth(d_gb, a_gb, fb, W)
                cin = meta["cam"]; fi = cin["f"] * W / cin["W"]
                rgb_gi, a_gi, d_gi = render_full(G_gt, np.asarray(cin["viewmat"], np.float32), fi, W)
            hsel_gt = head_select(Pg, neck, headj)
            Pg_head = Pg[hsel_gt]
            hc = Pg_head.mean(0).cpu().numpy() if len(Pg_head) > 100 else headj.cpu().numpy()
            hcam = head_cams(hc); fh = 800.0 * W / 512
            with torch.no_grad():
                rgb_gh, a_gh, _ = render_full(G_gt, hcam, fh, W)
            gt_kps, gt_ada, gt_arc, gt_spk = [], [], [], []
            for v in range(len(HEAD_VIEWS)):
                kp = None; sp = float("nan")
                if app is not None:
                    bgr = to_bgr(rgb_gh[v]); ff = biggest(app.get(bgr))
                    if ff is not None:
                        kp = ff.kps; sp = speckle_of(bgr, kp)
                        gt_ada.append(ada_vec(crop_photo(bgr, kp))); gt_arc.append(arc_vec(bgr, kp))
                    else:
                        gt_ada.append(None); gt_arc.append(None)
                gt_kps.append(kp); gt_spk.append(sp)

            strip_rows = {"gt": [rgb_gh[v] for v in (0, 2, 4, 6, 8)]}
            body_rows = {"gt": [rgb_gb[0], rgb_gb[1], (n_gb[0] * 0.5 + 0.5) * m_gb[0][..., None] + (~m_gb[0][..., None]).float()]}

            # ---- per method
            for mname, G in posed.items():
                op = G["opacities"] > 0.1
                pts = G["means"][op]
                d_p, _ = nn_dist(pts, Pg); d_g, _ = nn_dist(Pg, pts)
                with torch.no_grad():
                    rgb_pb, a_pb, d_pb = render_full(G, bc, fb, W)
                    n_pb, m_pb = normals_from_depth(d_pb, a_pb, fb, W)
                    rgb_pi, a_pi, _ = render_full(G, np.asarray(cin["viewmat"], np.float32), fi, W)
                m = m_pb & m_gb
                dot = (n_pb * n_gb).sum(-1).clamp(-1, 1)
                nl2 = float((n_pb - n_gb).norm(dim=-1)[m].mean()) if m.any() else float("nan")
                nang = float(torch.rad2deg(torch.acos(dot))[m].mean()) if m.any() else float("nan")
                ious = [float(((a_pb[v] > 0.5) & (a_gb[v] > 0.5)).sum() / ((a_pb[v] > 0.5) | (a_gb[v] > 0.5)).sum().clamp(min=1))
                        for v in range(len(BODY_YAWS))]
                iou_in = float(((a_pi[0] > 0.5) & (a_gi[0] > 0.5)).sum() / ((a_pi[0] > 0.5) | (a_gi[0] > 0.5)).sum().clamp(min=1))
                mb = (a_pb > 0.5) | (a_gb > 0.5); mi = (a_pi > 0.5) | (a_gi > 0.5)
                row = dict(name=name, set=s["set"], method=mname, scale=round(sb, 4), align_rms_cm=align_rms * 100,
                           align_sym_cm=align_sym * 100,
                           mhmr_fit_mm=pose.fit_err * 1000, canon_median_mm=canon_err * 1000, n_points=int(op.sum()),
                           chamfer_cm=float(0.5 * (d_p.mean() + d_g.mean())) * 100, p2s_cm=float(d_p.mean()) * 100,
                           gt2pred_cm=float(d_g.mean()) * 100, normal_l2=nl2, normal_deg=nang,
                           iou_views=float(np.mean(ious)), iou_input=iou_in,
                           psnr_views=float(np.mean([psnr_masked(rgb_pb[v], rgb_gb[v], mb[v]) for v in range(len(BODY_YAWS))])),
                           ssim_views=float(ssim(rgb_pb, rgb_gb).mean()), lpips_views=float(np.mean(lpips_of(rgb_pb, rgb_gb))),
                           psnr_input=psnr_masked(rgb_pi[0], rgb_gi[0], mi[0]), lpips_input=float(lpips_of(rgb_pi, rgb_gi)[0]))
                write("body", row)
                body_rows[mname] = [rgb_pb[0], rgb_pb[1], (n_pb[0] * 0.5 + 0.5) * m_pb[0][..., None] + (~m_pb[0][..., None]).float()]

                # head: NoW-style per-method rigid + scale alignment of the head region
                hsel = head_select(pts, neck, headj)
                hrow = dict(name=name, set=s["set"], method=mname)
                if hsel.sum() > 200 and len(Pg_head) > 200:
                    sh, Rh, th = icp(pts[hsel], Pg_head, iters=30, scale=True, trim=0.9, sym=True, s_bounds=(0.85, 1.15))
                    ph = sh * pts[hsel] @ Rh.T + th
                    pall = sh * pts @ Rh.T + th
                    dh_p, _ = nn_dist(ph, Pg); dh_g, _ = nn_dist(Pg_head, pall)
                    hrow.update(head_scale=sh, head_chamfer_mm=float(0.5 * (dh_p.mean() + dh_g.mean())) * 1000,
                                head_p2s_mm=float(dh_p.mean()) * 1000, head_gt2pred_mm=float(dh_g.mean()) * 1000)
                    Gh = rigid_apply(G, sh, Rh, th)
                else:
                    hrow.update(head_scale=float("nan"), head_chamfer_mm=float("nan"), head_p2s_mm=float("nan"),
                                head_gt2pred_mm=float("nan"))
                    Gh = G
                with torch.no_grad():
                    rgb_ph, a_ph, _ = render_full(Gh, hcam, fh, W)
                mh_ = (a_ph > 0.5) | (a_gh > 0.5)
                ss = ssim(rgb_ph, rgb_gh).tolist(); ll = lpips_of(rgb_ph, rgb_gh)
                vals = []
                for v, (yy, pp) in enumerate(HEAD_VIEWS):
                    vr = dict(name=name, set=s["set"], method=mname, yaw=yy, pitch=pp,
                              psnr=psnr_masked(rgb_ph[v], rgb_gh[v], mh_[v]), ssim=ss[v], lpips=ll[v],
                              id_ada=float("nan"), id_arc=float("nan"), det=float("nan"),
                              speckle=float("nan"), speckle_gt=gt_spk[v])
                    if app is not None and gt_kps[v] is not None:
                        bgr = to_bgr(rgb_ph[v])
                        vr["speckle"] = speckle_of(bgr, gt_kps[v])
                        vr["id_ada"] = float(ada_vec(crop_photo(bgr, gt_kps[v])) @ gt_ada[v])
                        ea = arc_vec(bgr, gt_kps[v])
                        if ea is not None and gt_arc[v] is not None:
                            vr["id_arc"] = float(ea @ gt_arc[v])
                        vr["det"] = float(biggest(app.get(bgr)) is not None)
                    write("head_views", vr); vals.append(vr)
                mean = lambda key, cond=lambda r: True: float(np.nanmean([r[key] for r in vals if cond(r)] or [np.nan]))
                hrow.update(psnr=mean("psnr"), ssim=mean("ssim"), lpips=mean("lpips"), id_ada=mean("id_ada"),
                            id_ada_novel=mean("id_ada", lambda r: abs(r["yaw"]) >= 30), id_arc=mean("id_arc"),
                            id_arc_novel=mean("id_arc", lambda r: abs(r["yaw"]) >= 30), det_rate=mean("det"),
                            speckle=mean("speckle"), speckle_gt=mean("speckle_gt"))
                write("head", hrow)
                strip_rows[mname] = [rgb_ph[v] for v in (0, 2, 4, 6, 8)]

            # ---- Track B: garment labels against the scan's ground-truth labels
            gpath = f"{a.trackb_dir}/{name}/groups.npz" if a.trackb_dir else None
            if gpath and os.path.exists(gpath) and "reg_V" in mesh.files and methods[0][0] in posed:
                grp = dict(np.load(gpath, allow_pickle=False))
                G = posed[methods[0][0]]; op = (G["opacities"] > 0.1).cpu().numpy()
                pts = G["means"][torch.as_tensor(op, device=dev)]
                _, jr = nn_dist(Pg, torch.as_tensor(mesh["reg_V"], device=dev))
                Lr = torch.as_tensor(mesh["reg_L"].astype(np.int64), device=dev)[jr]
                L_gt = torch.where((Lr == 1) | (Lr == 2), Lr, torch.zeros_like(Lr))
                dgp, jp = nn_dist(Pg, pts)
                hid = ~visible_from(Pg, cin["viewmat"], fi, W)                     # scan points the photo does not show
                for var, lab in grp.items():
                    if len(lab) != len(op):
                        print(f"    groups.npz ({var}) has {len(lab)} labels for {len(op)} Gaussians: skipped"); continue
                    lp_ = torch.as_tensor(lab[op].astype(np.int64), device=dev)
                    L_pr = lp_[jp]
                    r = dict(name=name, set=s["set"], variant=var, acc=float((L_pr == L_gt).float().mean()))
                    for gi, gname in ((1, "upper"), (2, "lower")):
                        inter = ((L_gt == gi) & (L_pr == gi)).sum(); uni = ((L_gt == gi) | (L_pr == gi)).sum()
                        r[f"iou_{gname}"] = float(inter / uni) if uni > 0 and (L_gt == gi).sum() > 500 else float("nan")
                        pa, pb_ = pts[lp_ == gi], Pg[L_gt == gi]
                        if len(pa) > 100 and len(pb_) > 500:
                            r[f"cd_{gname}_cm"] = float(0.5 * (nn_dist(pa, pb_)[0].mean() + nn_dist(pb_, pa)[0].mean())) * 100
                        else:
                            r[f"cd_{gname}_cm"] = float("nan")
                        r[f"gt_frac_{gname}"] = float((L_gt == gi).float().mean())
                    # the same on the hidden surface only
                    r["hidden_frac"] = float(hid.float().mean())
                    r["acc_hidden"] = float((L_pr[hid] == L_gt[hid]).float().mean()) if hid.sum() > 500 else float("nan")
                    for gi, gname in ((1, "upper"), (2, "lower")):
                        g_, p_ = (L_gt == gi) & hid, (L_pr == gi) & hid
                        uni = (g_ | p_).sum()
                        r[f"iou_{gname}_hidden"] = float((g_ & p_).sum() / uni) if uni > 0 and g_.sum() > 500 else float("nan")
                    write("garments", r)
                if si < a.strips:                                # label panel: GT labels | front-only | ours
                    pal = torch.tensor([[0.75, 0.75, 0.75], [0.85, 0.25, 0.2], [0.2, 0.35, 0.85]], device=dev)
                    _, jg = nn_dist(G_gt["means"], torch.as_tensor(mesh["reg_V"], device=dev))
                    Lg = torch.as_tensor(mesh["reg_L"].astype(np.int64), device=dev)[jg]
                    Lg = torch.where((Lg == 1) | (Lg == 2), Lg, torch.zeros_like(Lg))
                    vms = bc[[0, 2]]
                    tiles = [render_full(dict(G_gt, colors=pal[Lg]), vms, fb, W)[0]]
                    for var in ("front_only", "ours"):
                        if var in grp and len(grp[var]) == len(op):
                            lab = torch.as_tensor(grp[var].astype(np.int64), device=dev)
                            tiles.append(render_full(dict(G, colors=pal[lab]), vms, fb, W)[0])
                    img = np.hstack([np.vstack([tile(t[i], 256) for i in range(2)]) for t in tiles])
                    cv2.imwrite(f"{a.out}/strips/{name}_garments.jpg", img)

            if si < a.strips:
                order = ["gt"] + [m for m, _ in methods if m in strip_rows]
                img = np.vstack([np.hstack([tile(t, 192) for t in strip_rows[m]]) for m in order])
                cv2.imwrite(f"{a.out}/strips/{name}_head.jpg", img)
                img = np.vstack([np.hstack([tile(t, 256) for t in body_rows[m]]) for m in ["gt", methods[0][0]] if m in body_rows])
                cv2.imwrite(f"{a.out}/strips/{name}_body.jpg", img)
            n_done += 1
            print(f"    align: scale {sb:.3f}, rms {align_rms * 100:.1f} cm, two-way {align_sym * 100:.1f} cm | {time.time() - t0:.0f} s", flush=True)
            del G_gt, posed
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception as e:
            import traceback
            print(f"{name}: FAILED {type(e).__name__}: {e}"); traceback.print_exc()
    for fh, _ in writers.values():
        fh.close()
    print(f"{n_done} subjects evaluated in {time.time() - t_all:.0f} s (shard {a.shard})")


if __name__ == "__main__":
    main()

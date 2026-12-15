"""Stage 2 (PS1 Track A): multi-view identity-consistent refinement of LHM's head Gaussians.

Given the input photo I and LHM's canonical Gaussians G, we optimise residuals on the head subset H of G only
(optionally after splitting every head Gaussian into k children drawn from it, volume preserved):
    colour  c_i <- clip(c_i + dc_i, 0, 1),    position  mu_i <- mu_i + dmu_i,    i in H.
Objective (per subject):
    L = w_id * E_{v ~ V, t ~ T} [ 1 - cos( phi(I_crop), phi( t( A_v( R(G', pi_v) ) ) ) ) ]          (identity)
      + w_ph * || m * ( G_s * A_*( R(G', pi_*) ) - G_s * I_crop ) ||_1 / |m|                       (photo anchor)
      + w_c * mean_i ||dc_i||^2 + w_mu * mean_i ||dmu_i||^2 / (eps*H_body)^2                       (stay near LHM)
  phi   : ArcFace IR-101 (CVLFace, WebFace4M), frozen; target = flip-averaged embedding of the photo crop.
          Evaluation uses *different* networks (AdaFace IR-101 WebFace12M, insightface w600k_r50).
  V     : training views, yaw in {0, +-15, +-30} (PS1 Track A), never +-45 (held out).
  A_v   : similarity warp to the ArcFace 5-point template, from the subject's 3D face keypoints
          (triangulated from multi-view detections) projected into view v -- differentiable bilinear warp.
  T     : EOT augmentations (expectation over transformations): view jitter (yaw +-4, pitch +-6 deg),
          alignment jitter (+-5 % scale, +-4 deg, +-3 px), random background colour, brightness / contrast,
          random blur. Stops the optimiser from 'fooling' phi with a texture that only works for one exact image.
  pi_*  : pose-matched camera (reproduces the photo's head pose); G_s = Gaussian blur (sigma 1 px);
          m = inner-face ellipse with the mouth masked out (LHM's canonical face has a neutral expression).

Robust variant ('robust'): the base method above can lower the identity loss with fine-scale colour speckle that
face-recognition networks respond to but people do not see as identity. Two changes remove that freedom:
  (1) Graph low-pass parametrisation. The residuals are no longer free per Gaussian. With A the averaging operator
      on the kNN graph (k = 8) of the head Gaussian centres, (A x)_i = (x_i + sum_{j in N(i)} x_j) / (k + 1):
          dc  = A^{m_y} y(z) 1^T + A^{m_c} (z - y(z) 1^T),   y(z) = channel mean of z      (z: free, N x 3)
          dmu = A^{m_mu} w                                                                  (w: free, N x 3)
      i.e. a low-pass filter on the Gaussian surface (radius ~ sqrt(m) neighbour spacings), stronger on chroma
      (m_c = 8) than on luminance (m_y = 2), as in natural images. High-frequency colour patterns are no longer
      representable at all, whatever the loss weights.
  (2) Resolution EOT. Every identity view is degraded before phi: Gaussian blur (sigma 0.5-1.5 px) or down-sampling
      to 40-80 px and back, plus pixel noise (sigma <= 0.03). The loss can then only be lowered by identity cues
      that survive a loss of resolution (shape, tone, layout), not by texture that exists only at full resolution.
'robust_no_resaug' and 'robust_no_lowpass' each drop one of the two.

TV variant ('tv', 'tv_strong'): instead of forbidding high frequencies (robust), make them expensive while keeping
edges. With E the kNN graph (k = 8) of the head Gaussian centres and dc_ij = dc_i - dc_j split into its luminance
change y_ij (channel mean) and chroma change c_ij = dc_ij - y_ij 1,
    L += w_tv * mean_{(i,j) in E} [ sqrt( 3 y_ij^2 + lam_c ||c_ij||^2 + delta^2 ) - delta ]     (lam_c = 4, delta = 0.01)
a vectorial Charbonnier total variation of the colour *residual* (LHM's own texture is not smoothed). Like TV (L1 on
differences) it is cheap for a few sharp, coherent changes (brows, lips, shading) and expensive for many small
independent ones (speckle); the joint norm makes the three channels change at the same edges, and lam_c > 1 charges
chroma more than luminance, as in natural images. delta makes it smooth (quadratic) for tiny differences.
"""
import argparse, csv, json, os, sys, time, zlib, contextlib, io
import numpy as np, cv2, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ALL_YAWS = (0, 15, -15, 30, -30)
LOWPASS = (2, 8, 2)               # graph low-pass steps for (luminance, chroma, position offsets)
BASE = dict(w_id=1.0, w_ph=2.0, eot=True, offsets=True, densify=4, yaws=ALL_YAWS,
            w_c=5.0, w_mu=1.0, eps=0.005, lr_c=0.005, lr_mu=3e-5, lowpass=None, knn=8, res_aug=False,
            w_tv=0.0, tv_chroma=4.0, tv_delta=0.01)
CONFIGS = {                       # 'full' = base method; 'robust' = base + (1) + (2); the rest change one ingredient
    "full": {},
    "no_densify": dict(densify=0),
    "colors_only": dict(offsets=False),
    "frontal_only": dict(yaws=(0,)),
    "id_eot": dict(w_ph=0.0),
    "id_only": dict(w_ph=0.0, eot=False),
    "photo_only": dict(w_id=0.0, eot=False),
    "robust": dict(lowpass=LOWPASS, res_aug=True),
    "robust_no_resaug": dict(lowpass=LOWPASS),
    "robust_no_lowpass": dict(res_aug=True),
    "tv": dict(w_tv=1.0),                  # base + graph-TV prior on the colour residual
    "tv_strong": dict(w_tv=4.0),
}


def graph_tv(x, nbr, chroma_w=4.0, delta=0.01):
    """Vectorial Charbonnier total variation of a colour field x (N,3) on the kNN graph nbr (N,k): mean over edges of
    sqrt(3 dy^2 + chroma_w ||dc||^2 + delta^2) - delta, dy = change of the channel mean, dc = the rest of the change.
    chroma_w = 1 gives sqrt(||x_i - x_j||^2 + delta^2) - delta."""
    d = x[:, None, :] - x[nbr]                                   # (N,k,3)
    y = d.mean(-1, keepdim=True)
    q = 3 * y[..., 0] ** 2 + chroma_w * ((d - y) ** 2).sum(-1)
    return (torch.sqrt(q + delta ** 2) - delta).mean()


def gaussian_blur(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.pad(x, (k // 2,) * 4, mode="reflect")
    x = F.conv2d(x, w.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(x, w.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)


@torch.no_grad()
def train_model_scores(g, fr, kp3d, arc, e_t, W, yaws=(0, 15, -15, 30, -30, 45, -45)):
    """Diagnostic only: cosine under the *training* network at clean views (not an evaluation metric)."""
    FOC = 1300.0 * W / 512
    vms = [head_camera(fr, y, 0.0, f=FOC)[0] for y in yaws]
    imgs = render(g, np.stack(vms), FOC, W, W)
    Ms = np.stack([similarity(project(kp3d, vm, FOC, W, W), ARCFACE_DST) for vm in vms])
    e = embed(arc, warp_affine(imgs, Ms))
    return {f"{y:+d}": round(float(v), 4) for y, v in zip(yaws, (e @ e_t[0]).tolist())}


def refine(subject, cam, ply, cfg, arc, iters, W, views_per_iter, out_ply):
    rng = np.random.default_rng(zlib.crc32(subject["name"].encode()))
    torch.manual_seed(zlib.crc32(subject["name"].encode()) % 2 ** 31)
    FOC = 1300.0 * W / 512
    fr = dict(up=np.array(cam["up"], np.float32), fwd=np.array(cam["fwd"], np.float32),
              center=np.array(cam["center"], np.float32), height=cam["height"])
    kp3d = np.array(cam["kp3d"], np.float32)
    photo = cv2.imread(subject["input"])
    crop_in = torch.tensor(crop_photo(photo, np.array(cam["photo_kps"], np.float32)), device=dev).permute(2, 0, 1)[None]
    with torch.no_grad():
        e_t = F.normalize(embed(arc, crop_in) + embed(arc, crop_in.flip(-1)), dim=-1)   # identity target
    tgt_ph = gaussian_blur(crop_in, 1.0)
    mask_ph = torch.tensor(face_region_mask(112, 0.0), device=dev)

    raw = load_raw(ply)
    hm = head_mask_for(raw["xyz"], fr)
    if cfg["densify"]:
        raw, hm = densify(raw, hm, cfg["densify"], seed=0)
    g0 = to_render(raw)
    hidx = torch.tensor(np.where(hm)[0], device=dev)
    dc = torch.zeros(len(hidx), 3, device=dev, requires_grad=True)     # free parameters (z, w in the docstring)
    dmu = torch.zeros(len(hidx), 3, device=dev, requires_grad=True)
    nbr = knn_graph(g0["means"][hidx], cfg["knn"]) if (cfg["lowpass"] or cfg["w_tv"] > 0) else None

    def residuals():
        """Effective colour / position residuals: the free parameters, or their graph low-pass (robust variant)."""
        if not cfg["lowpass"]:
            return dc, dmu
        m_y, m_c, m_mu = cfg["lowpass"]
        return lowpass_color(dc, nbr, m_y, m_c), graph_lowpass(dmu, nbr, m_mu)

    groups = [{"params": [dc], "lr": cfg["lr_c"]}]
    if cfg["offsets"]:
        groups.append({"params": [dmu], "lr": cfg["lr_mu"] * fr["height"]})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * i / max(iters, 1))))
    eps = cfg["eps"] * fr["height"]
    before = train_model_scores(g0, fr, kp3d, arc, e_t, W)
    pose = cam["pose_in"]
    hist, t0 = [], time.time()
    for it in range(iters):
        dce, dmue = residuals()
        means = g0["means"].index_add(0, hidx, dmue) if cfg["offsets"] else g0["means"]
        colors = g0["colors"].index_add(0, hidx, dce).clamp(0, 1)
        g = dict(g0, means=means, colors=colors)
        vms, Ms, bgs = [], [], []
        B = views_per_iter if cfg["w_id"] > 0 else 0
        for _ in range(B):
            yaw, pitch = float(rng.choice(cfg["yaws"])), 0.0
            if cfg["eot"]:
                yaw += rng.uniform(-4, 4); pitch = rng.uniform(-6, 6)
            vm = head_camera(fr, yaw, pitch, f=FOC)[0]
            M = similarity(project(kp3d, vm, FOC, W, W), ARCFACE_DST)
            vms.append(vm); Ms.append(jitter_similarity(M, rng) if cfg["eot"] else M)
            bgs.append(rng.uniform(0, 1, 3) if cfg["eot"] else np.ones(3))
        if cfg["w_ph"] > 0:
            vm = head_camera(fr, pose["yaw"], pose["pitch"], f=FOC)[0]
            vms.append(vm); Ms.append(similarity(project(kp3d, vm, FOC, W, W), ARCFACE_DST)); bgs.append(np.ones(3))
        imgs = render(g, np.stack(vms), FOC, W, W, bg=torch.tensor(np.stack(bgs), dtype=torch.float32, device=dev))
        crops = warp_affine(imgs, np.stack(Ms))
        loss = torch.zeros((), device=dev); li = lp = torch.zeros(())
        if B:
            x = crops[:B]
            if cfg["eot"]:
                bri = torch.tensor(rng.uniform(0.85, 1.15, (B, 1, 1, 1)), dtype=torch.float32, device=dev)
                con = torch.tensor(rng.uniform(0.85, 1.15, (B, 1, 1, 1)), dtype=torch.float32, device=dev)
                m = x.mean((1, 2, 3), keepdim=True)
                x = ((x - m) * con + m) * bri
                if cfg["res_aug"]:                              # resolution EOT (robust variant): always degrade
                    if rng.random() < 0.5:
                        x = gaussian_blur(x, float(rng.uniform(0.5, 1.5)))
                    else:
                        r = int(rng.integers(40, 81))
                        x = gaussian_blur(x, 0.45 * 112 / r)    # anti-alias, then down to r px and back up
                        x = F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False)
                        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
                    x = x + float(rng.uniform(0.0, 0.03)) * torch.randn_like(x)
                elif rng.random() < 0.5:
                    x = gaussian_blur(x, float(rng.uniform(0.3, 1.0)))
                x = x.clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                e = embed(arc, x)
            li = (1 - e.float() @ e_t[0]).mean()
            loss = loss + cfg["w_id"] * li
        if cfg["w_ph"] > 0:
            r = gaussian_blur(crops[-1:], 1.0)
            lp = ((r - tgt_ph).abs() * mask_ph).sum() / (3 * mask_ph.sum())
            loss = loss + cfg["w_ph"] * lp
        lc = (dce ** 2).sum(1).mean()
        lm = (dmue ** 2).sum(1).mean() / eps ** 2 if cfg["offsets"] else torch.zeros((), device=dev)
        loss = loss + cfg["w_c"] * lc + cfg["w_mu"] * lm
        ltv = torch.zeros((), device=dev)
        if cfg["w_tv"] > 0:
            ltv = graph_tv(dce, nbr, cfg["tv_chroma"], cfg["tv_delta"])
            loss = loss + cfg["w_tv"] * ltv
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % 25 == 0 or it == iters - 1:
            hist.append(dict(it=it, loss=float(loss), id=float(li), photo=float(lp), reg_c=float(lc), reg_mu=float(lm), tv=float(ltv)))
    with torch.no_grad():
        dce, dmue = residuals()
        colors = g0["colors"].index_add(0, hidx, dce).clamp(0, 1)
        means = g0["means"].index_add(0, hidx, dmue) if cfg["offsets"] else g0["means"]
        raw["f_dc"] = ((colors - 0.5) / C0).cpu().numpy().astype(np.float32)
        raw["xyz"] = means.cpu().numpy().astype(np.float32)
        save_raw(out_ply, raw)
        after = train_model_scores(dict(g0, means=means, colors=colors), fr, kp3d, arc, e_t, W)
    return dict(name=subject["name"], n_gaussians=int(raw["xyz"].shape[0]), n_head=int(len(hidx)),
                time_s=round(time.time() - t0, 1), mean_abs_dc=float(dce.abs().mean()),
                tv_final=float(graph_tv(dce, nbr, cfg["tv_chroma"], cfg["tv_delta"])) if nbr is not None else float("nan"),
                mean_dmu_mm=float(dmue.norm(dim=1).mean() * 1000) if cfg["offsets"] else 0.0,
                train_model_cos_before=before, train_model_cos_after=after, history=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply_dir", required=True); ap.add_argument("--testset", required=True)
    ap.add_argument("--cameras", required=True); ap.add_argument("--out_root", required=True)
    ap.add_argument("--configs", default="all"); ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--res", type=int, default=512); ap.add_argument("--views_per_iter", type=int, default=4)
    ap.add_argument("--cache", default="/tmp/lhm/face_models"); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    names = list(CONFIGS) if a.configs == "all" else a.configs.split(",")
    with contextlib.redirect_stdout(io.StringIO()):
        arc = load_cvlface("minchul/cvlface_arcface_ir101_webface4m", a.cache)
    cams = json.load(open(a.cameras))
    subjects = [s for s in csv.DictReader(open(a.testset)) if s["name"] in cams]
    if a.only:
        subjects = [s for s in subjects if s["name"] in a.only.split(",")]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for cname in names:
        cfg = {**BASE, **CONFIGS[cname]}
        out = f"{a.out_root}/{cname}"; os.makedirs(f"{out}/logs", exist_ok=True)
        json.dump(dict(cfg, iters=a.iters, res=a.res, views_per_iter=a.views_per_iter), open(f"{out}/config.json", "w"), indent=1)
        t = time.time()
        for s in subjects:
            out_ply = f"{out}/{s['name']}.ply"
            if os.path.exists(out_ply) and os.path.exists(f"{out}/logs/{s['name']}.json"):
                continue                                    # resume after an interruption
            try:
                log = refine(s, cams[s["name"]], f"{a.ply_dir}/{s['name']}.ply", cfg, arc, a.iters, a.res,
                             a.views_per_iter, out_ply)
            except Exception:                               # one bad subject must not stop the whole run
                import traceback
                print(f"[{cname}] {s['name']}: FAILED\n{traceback.format_exc()}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            json.dump(log, open(f"{out}/logs/{s['name']}.json", "w"), indent=1)
            b, af = log["train_model_cos_before"], log["train_model_cos_after"]
            print(f"[{cname}] {s['name']}: {log['time_s']}s  train-net cos @0 {b['+0']:.3f}->{af['+0']:.3f}"
                  f"  @+30 {b['+30']:.3f}->{af['+30']:.3f}  @+45(held-out) {b['+45']:.3f}->{af['+45']:.3f}", flush=True)
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0
        print(f"[{cname}] done in {time.time() - t:.0f} s, peak GPU memory {peak:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()

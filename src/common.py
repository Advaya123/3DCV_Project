"""Shared code for PS1 Track A, Stage 2: Gaussian I/O, cameras, rendering, face alignment, face models.

Conventions
  * Gaussians come from LHM's canonical-pose .ply (standard 3DGS layout, SH degree 0).
  * Cameras are OpenCV world->camera matrices (x right, y down, z forward), pinhole K with c = (W/2, H/2).
  * Pixel coordinates follow gsplat: pixel (i, j) has its centre at (j + 0.5, i + 0.5).
    insightface / OpenCV use integer pixel centres, so  opencv_xy = gsplat_xy - 0.5.
"""
import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement

C0 = 0.28209479177387814
dev = "cuda" if torch.cuda.is_available() else "cpu"
PLY_FIELDS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
# insightface's 5-point ArcFace template for 112x112 crops (eyes, nose, mouth corners)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


# ----------------------------------------------------------------------------- Gaussians
def load_raw(path):
    """Raw PLY fields: xyz, f_dc (SH DC), opacity (logit), scale (log), rot (wxyz, unnormalised)."""
    v = PlyData.read(path)["vertex"]
    a = lambda *k: np.stack([np.asarray(v[x], np.float32) for x in k], 1)
    return dict(xyz=a("x", "y", "z"), f_dc=a("f_dc_0", "f_dc_1", "f_dc_2"),
                opacity=np.asarray(v["opacity"], np.float32)[:, None],
                scale=a("scale_0", "scale_1", "scale_2"), rot=a("rot_0", "rot_1", "rot_2", "rot_3"))


def save_raw(path, r):
    n = r["xyz"].shape[0]
    cols = np.concatenate([r["xyz"], np.zeros((n, 3), np.float32), r["f_dc"], r["opacity"],
                           r["scale"], r["rot"]], 1).astype(np.float32)
    arr = np.zeros(n, dtype=[(k, "f4") for k in PLY_FIELDS])
    for i, k in enumerate(PLY_FIELDS):
        arr[k] = cols[:, i]
    PlyData([PlyElement.describe(arr, "vertex")]).write(path)


def to_render(r, device=dev):
    """Raw fields -> activated tensors used by the rasteriser."""
    t = lambda x: torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)
    return dict(means=t(r["xyz"]), quats=F.normalize(t(r["rot"]), dim=-1), scales=torch.exp(t(r["scale"])),
                opacities=torch.sigmoid(t(r["opacity"][:, 0])), colors=(t(r["f_dc"]) * C0 + 0.5).clamp(0, 1))


def load_gaussians(path, device=dev):
    return to_render(load_raw(path), device)


def quat_to_rotmat(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def densify(r, mask, k=4, seed=0):
    """Split every masked Gaussian into k children drawn from the parent N(mu, Sigma) (3DGS-style split).
    Child scales are divided by k^(1/3) so the summed volume equals the parent's. Returns (raw, child_mask)."""
    rng = np.random.default_rng(seed)
    idx = np.where(mask)[0]
    R = quat_to_rotmat(r["rot"][idx])
    s = np.exp(r["scale"][idx])
    z = rng.standard_normal((len(idx), k, 3)).astype(np.float32)
    offs = np.einsum("mij,mkj->mki", R, z * s[:, None, :])
    child = dict(xyz=(r["xyz"][idx][:, None, :] + offs).reshape(-1, 3),
                 f_dc=np.repeat(r["f_dc"][idx], k, 0), opacity=np.repeat(r["opacity"][idx], k, 0),
                 scale=np.repeat(r["scale"][idx] - np.log(k) / 3.0, k, 0), rot=np.repeat(r["rot"][idx], k, 0))
    keep = ~mask
    out = {key: np.concatenate([r[key][keep], child[key]], 0).astype(np.float32) for key in r}
    return out, np.concatenate([np.zeros(int(keep.sum()), bool), np.ones(len(idx) * k, bool)])


# ----------------------------------------------------------------------------- cameras
def look_at(eye, target, up):
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    M = np.eye(4); M[:3, :3] = np.stack([r, d, f]); M[:3, 3] = -M[:3, :3] @ eye
    return M.astype(np.float32)  # OpenCV world->camera (x right, y down, z forward)


# The canonical .ply has no fixed convention for which axis is up / which way the body faces.
CANDIDATES = [((0, 1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, -1)), ((0, -1, 0), (0, 0, 1)),
              ((0, -1, 0), (0, 0, -1)), ((0, 0, 1), (0, -1, 0)), ((0, 0, 1), (0, 1, 0))]


def head_frame(xyz, up, fwd, top=0.13):
    """Head centre / body height for a given (up, forward) hypothesis. top = head fraction of body height."""
    up, fwd = np.array(up, np.float32), np.array(fwd, np.float32)
    lat = np.cross(up, fwd)
    h = xyz @ up
    lo, hi = np.percentile(h, 0.1), np.percentile(h, 99.9)
    Hb = hi - lo
    m = h > hi - top * Hb
    s = xyz @ lat
    m &= np.abs(s - np.median(s[m])) < 0.075 * Hb          # drop T-pose hands
    center = xyz[m].mean(0) if m.sum() > 10 else xyz[np.argmax(h)]
    return dict(up=up, fwd=fwd, center=center.astype(np.float32), height=float(Hb), head_mask=m)


def head_mask_for(xyz, fr, top=0.17):
    """Gaussians that Stage 2 may change: top `top` of the body (head + upper neck), near the head centre."""
    up, fwd = np.asarray(fr["up"], np.float32), np.asarray(fr["fwd"], np.float32)
    lat = np.cross(up, fwd); Hb = fr["height"]
    h = xyz @ up; hi = np.percentile(h, 99.9)
    s = xyz @ lat; s0 = np.asarray(fr["center"]) @ lat
    return (h > hi - top * Hb) & (np.abs(s - s0) < 0.09 * Hb)


def head_camera(fr, yaw_deg, pitch_deg=0.0, dist=0.6, f=1300.0):
    """Camera on a sphere around the head: yaw about `up`, pitch towards `up`. f=1300 at 512 px -> head ~280 px."""
    up, fwd = np.asarray(fr["up"], np.float64), np.asarray(fr["fwd"], np.float64)
    y, p = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    lat = np.cross(up, fwd)
    d = np.cos(p) * (np.cos(y) * fwd + np.sin(y) * lat) + np.sin(p) * up
    c = np.asarray(fr["center"], np.float64)
    return look_at(c + dist * fr["height"] * d, c, up), float(f)


def intrinsics(f, W, H):
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)


def project(X, viewmat, f, W, H):
    """World points (N,3) -> OpenCV pixel coordinates (N,2) (integer pixel centres)."""
    Xc = X @ viewmat[:3, :3].T + viewmat[:3, 3]
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + W / 2, f * Xc[:, 1] / Xc[:, 2] + H / 2], 1) - 0.5


def unproject(uv, depth, viewmat, f, W, H):
    """OpenCV pixel coords (N,2) + camera depth (N,) -> world points (N,3)."""
    g = uv + 0.5
    Xc = np.stack([(g[:, 0] - W / 2) / f * depth, (g[:, 1] - H / 2) / f * depth, depth], 1)
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    return (Xc - t) @ R


# ----------------------------------------------------------------------------- rendering
def render(g, viewmats, f, W=512, H=512, bg=None, depth=False):
    """Render C views. viewmats: (C,4,4) or (4,4). bg: None (white) or (C,3) tensor. Returns (C,H,W,3) [, (C,H,W)]."""
    vm = torch.as_tensor(np.asarray(viewmats), device=g["means"].device, dtype=torch.float32)
    if vm.dim() == 2:
        vm = vm[None]
    C = vm.shape[0]
    K = torch.as_tensor(intrinsics(f, W, H), device=vm.device)[None].expand(C, 3, 3).contiguous()
    if bg is None:
        bg = torch.ones(C, 3, device=vm.device)
    if g["means"].is_cuda:
        from gsplat import rasterization
        out, alpha, _ = rasterization(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                      vm, K, W, H, render_mode="RGB+ED" if depth else "RGB")
        rgb = out[..., :3] + (1 - alpha) * bg[:, None, None, :]
        return (rgb.clamp(0, 1), out[..., 3]) if depth else rgb.clamp(0, 1)
    return render_torch(g, vm, K, W, H, bg, depth)          # CPU fallback, only for local tests


def render_torch(g, vm, K, W, H, bg, depth=False, chunk=1024):
    """Slow reference EWA splatting in plain PyTorch (CPU tests only). Same conventions as gsplat."""
    outs, deps = [], []
    q = g["quats"]; w, x, y, z = q.unbind(-1)
    Rq = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    M = Rq * g["scales"][:, None, :]
    Sig = M @ M.transpose(1, 2)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    pix = torch.stack([xs + 0.5, ys + 0.5], -1).reshape(-1, 2)
    for c in range(vm.shape[0]):
        R, t = vm[c, :3, :3], vm[c, :3, 3]
        Xc = g["means"] @ R.T + t
        zc = Xc[:, 2]
        fx, fy, cx, cy = K[c, 0, 0], K[c, 1, 1], K[c, 0, 2], K[c, 1, 2]
        m2 = torch.stack([fx * Xc[:, 0] / zc + cx, fy * Xc[:, 1] / zc + cy], -1)
        J = torch.zeros(Xc.shape[0], 2, 3)
        J[:, 0, 0] = fx / zc; J[:, 0, 2] = -fx * Xc[:, 0] / zc ** 2
        J[:, 1, 1] = fy / zc; J[:, 1, 2] = -fy * Xc[:, 1] / zc ** 2
        S2 = J @ (R @ Sig @ R.T) @ J.transpose(1, 2) + 0.3 * torch.eye(2)
        rad = 3 * torch.sqrt(torch.linalg.eigvalsh(S2)[:, 1])
        vis = (zc > 0.01) & (m2[:, 0] + rad > 0) & (m2[:, 0] - rad < W) & (m2[:, 1] + rad > 0) & (m2[:, 1] - rad < H)
        idx = torch.where(vis)[0]
        idx = idx[torch.argsort(zc[idx])]
        Si = torch.linalg.inv(S2[idx]); mu = m2[idx]; op = g["opacities"][idx]; col = g["colors"][idx]; zz = zc[idx]
        img, dep = [], []
        for p0 in range(0, pix.shape[0], chunk):
            d = pix[p0:p0 + chunk][:, None, :] - mu[None]                      # (P,N,2)
            pw = -0.5 * torch.einsum("pni,nij,pnj->pn", d, Si, d)
            a = (op[None] * torch.exp(pw)).clamp(max=0.99)
            a = a * (a > 1 / 255)
            T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1]], 1), 1)
            wgt = a * T
            acc = wgt.sum(1, keepdim=True)
            img.append(wgt @ col + (1 - acc) * bg[c][None])
            dep.append((wgt @ zz[:, None]) / acc.clamp(min=1e-6))
        outs.append(torch.cat(img).reshape(H, W, 3)); deps.append(torch.cat(dep).reshape(H, W))
    rgb = torch.stack(outs).clamp(0, 1)
    return (rgb, torch.stack(deps)) if depth else rgb


def to_bgr(img):
    import cv2
    return cv2.cvtColor((img.detach().float().cpu().numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


# ----------------------------------------------------------------------------- face alignment
def similarity(src, dst):
    """Least-squares similarity (Umeyama) mapping src (N,2) -> dst (N,2). Returns 2x3 matrix (OpenCV style)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0); s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(2); D[1, 1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / (s0 ** 2).sum() * len(src)
    M = np.zeros((2, 3)); M[:, :2] = sc * R; M[:, 2] = md - sc * R @ ms
    return M.astype(np.float32)


def warp_affine(img, M, size=112):
    """Differentiable cv2.warpAffine(img, M, (size, size)) with bilinear sampling and black borders.
    img: (B,H,W,3) in [0,1]; M: (B,2,3) mapping source pixels -> crop pixels. Returns (B,3,size,size)."""
    B, H, W, _ = img.shape
    M = torch.as_tensor(np.asarray(M), dtype=torch.float32, device=img.device)
    A = torch.cat([M, torch.tensor([0, 0, 1.0], device=img.device).expand(B, 1, 3)], 1)
    Ai = torch.linalg.inv(A)[:, :2]                                              # crop px -> source px
    v, u = torch.meshgrid(torch.arange(size, device=img.device, dtype=torch.float32),
                          torch.arange(size, device=img.device, dtype=torch.float32), indexing="ij")
    uv1 = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)
    src = uv1 @ Ai.transpose(1, 2)                                               # (B,size*size,2)
    grid = torch.stack([(src[..., 0] + 0.5) / W * 2 - 1, (src[..., 1] + 0.5) / H * 2 - 1], -1)
    out = F.grid_sample(img.permute(0, 3, 1, 2), grid.reshape(B, size, size, 2), mode="bilinear",
                        padding_mode="zeros", align_corners=False)
    return out


def jitter_similarity(M, rng, scale=0.05, rot_deg=4.0, shift=3.0, size=112):
    """Random small similarity applied after M (in crop space, about the crop centre): EOT alignment noise."""
    s = 1 + rng.uniform(-scale, scale); a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    c = size / 2
    J = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0], [0, 0, 1]])
    T1 = np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1.0]]); T2 = np.array([[1, 0, c + rng.uniform(-shift, shift)],
                                                                        [0, 1, c + rng.uniform(-shift, shift)], [0, 0, 1.0]])
    A = np.vstack([M, [0, 0, 1]])
    return (T2 @ J @ T1 @ A)[:2].astype(np.float32)


def face_region_mask(size=112, mouth_weight=0.0):
    """Soft inner-face ellipse in ArcFace template space, with the mouth region down-weighted
    (expression differs between the photo and LHM's neutral canonical face)."""
    v, u = np.mgrid[0:size, 0:size].astype(np.float32)
    s = size / 112.0
    ell = ((u - 56 * s) / (40 * s)) ** 2 + ((v - 62 * s) / (50 * s)) ** 2 <= 1.0
    mouth = (np.abs(u - 56 * s) < 24 * s) & (v > 80 * s) & (v < 104 * s)
    m = ell.astype(np.float32); m[mouth] *= mouth_weight
    return m


# ----------------------------------------------------------------------------- face models
def face_app(ins_root, det=True):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=ins_root, providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition", "landmark_2d_106", "landmark_3d_68"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def biggest(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None


def load_cvlface(repo_id, cache, device=dev):
    """CVLFace models from HuggingFace (minchul/...). Input: RGB 112x112 in [-1, 1]."""
    from huggingface_hub import snapshot_download
    import yaml
    from omegaconf import OmegaConf
    path = snapshot_download(repo_id, local_dir=os.path.join(cache, repo_id.split("/")[-1]))
    for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
        del sys.modules[k]
    sys.path.insert(0, path); cwd = os.getcwd(); os.chdir(path)
    try:
        from models import get_model
        model = get_model(OmegaConf.create(dict(yaml.safe_load(open("pretrained_model/model.yaml")))))
        model.load_state_dict_from_path("pretrained_model/model.pt")
    finally:
        os.chdir(cwd); sys.path.pop(0)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval().to(device)


def embed(model, x):
    """x: (B,3,112,112) RGB in [0,1] -> L2-normalised embeddings (B,512). Differentiable."""
    out = model((x - 0.5) / 0.5)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return F.normalize(out.float(), dim=-1)


def crop_photo(bgr, kps, size=112):
    """Aligned RGB crop (size x size, float [0,1]) of a photo, insightface norm_crop convention."""
    import cv2
    M = similarity(kps, ARCFACE_DST * size / 112.0)
    crop = cv2.warpAffine(bgr, M, (size, size), borderValue=0.0)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def nme_sim_aligned(src, dst, iod):
    M = similarity(src, dst)
    return float(np.linalg.norm(src @ M[:, :2].T + M[:, 2] - dst, axis=1).mean() / iod)


def load_mbf(ins_root):
    """insightface MobileFaceNet recogniser (buffalo_s / w600k_mbf). Its architecture differs from the training
    network (IResNet-101) and from both other evaluators (IResNet-101 / -50), so texture tuned to IResNets transfers
    to it less. Returns f(crop_rgb 112x112 float [0,1]) -> unit embedding, or None if it cannot be loaded."""
    import glob, cv2
    try:
        from insightface.utils import storage
        from insightface.model_zoo import get_model
        d = storage.ensure_available("models", "buffalo_s", root=ins_root)
        path = sorted(glob.glob(os.path.join(d, "**", "*mbf*.onnx"), recursive=True))[0]
        rec = get_model(path, providers=["CPUExecutionProvider"]); rec.prepare(ctx_id=-1)
    except Exception as e:
        print("WARNING: MobileFaceNet evaluator unavailable, its columns will be empty:", repr(e), flush=True)
        return None

    def f(crop_rgb):
        bgr = cv2.cvtColor((np.clip(crop_rgb, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        v = np.asarray(rec.get_feat(bgr), np.float64).reshape(-1)
        return v / max(np.linalg.norm(v), 1e-12)
    return f


_T = 160
_yy, _xx = np.mgrid[0:_T, 0:_T]
SPECKLE_MASK = (((_xx - 80) / 52.0) ** 2 + ((_yy - 88) / 66.0) ** 2) <= 1.0     # inner face of a 160 px aligned tile


def speckle_index(bgr160):
    """Colour-speckle index of a 160x160 aligned face tile (no neural network involved):
    RMS fine-scale chroma variation / RMS fine-scale luminance variation, in CIELAB, fine scale = image minus its
    Gaussian blur (sigma 2 px), inside the inner face. In natural images chroma varies much less than luminance at
    fine scales (the reason JPEG subsamples chroma); 'rainbow' adversarial texture raises the ratio.
    Returns (index, chroma_rms, luminance_rms)."""
    import cv2
    lab = cv2.cvtColor(bgr160, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = (lab - cv2.GaussianBlur(lab, (0, 0), 2.0))[SPECKLE_MASK]
    c = float(np.sqrt((d[:, 1] ** 2 + d[:, 2] ** 2).mean())); l = float(np.sqrt((d[:, 0] ** 2).mean()))
    return c / max(l, 1e-6), c, l


# ----------------------------------------------------------------------------- graph low-pass (Stage 2, robust)
def knn_graph(x, k=8, chunk=1024):
    """(N,k) indices of each point's k nearest *other* points; x: (N,3) torch tensor. Exact distances."""
    x = x - x.mean(0, keepdim=True)
    n = x.shape[0]; k = min(k, n - 1)
    out = []
    for s in range(0, n, chunk):
        d = torch.cdist(x[s:s + chunk], x, compute_mode="donot_use_mm_for_euclid_dist")
        r = torch.arange(d.shape[0], device=x.device)
        d[r, r + s] = float("inf")
        out.append(d.topk(k, dim=1, largest=False).indices)
    return torch.cat(out)


def graph_lowpass(x, nbr, m):
    """m steps of x_i <- (x_i + sum_{j in N(i)} x_j) / (k + 1): random-walk diffusion on the kNN graph of the
    Gaussian centres, i.e. a low-pass filter whose radius grows like sqrt(m) neighbour spacings. Linear, so
    gradients flow through it."""
    for _ in range(int(m)):
        x = (x + x[nbr].sum(1)) / (nbr.shape[1] + 1)
    return x


def lowpass_color(z, nbr, m_lum, m_chroma):
    """Opponent split of a colour field z (N,3): luminance (channel mean) and chroma (z minus it) are low-passed
    separately, chroma more strongly -- natural images carry little fine-scale chroma (cf. 4:2:0 subsampling)."""
    y = z.mean(1, keepdim=True)
    return graph_lowpass(y, nbr, m_lum).expand(-1, 3) + graph_lowpass(z - y, nbr, m_chroma)


# ----------------------------------------------------------------------------- 3D face keypoints
def lift_keypoints(g, fr, app, W=512, H=512):
    """Detect the 5 face keypoints in the frontal render and lift them to 3D with the rendered depth."""
    vm, f = head_camera(fr, 0.0, f=1300.0 * W / 512)
    with torch.no_grad():
        rgb, dep = render(g, vm, f, W, H, depth=True)
    face = biggest(app.get(to_bgr(rgb[0])))
    if face is None:
        return None
    d = dep[0].cpu().numpy()
    z = []
    for (u, v) in face.kps:                      # median depth in a 5x5 window (robust to edges)
        ui, vi = int(round(u)), int(round(v))
        z.append(np.median(d[max(vi - 2, 0):vi + 3, max(ui - 2, 0):ui + 3]))
    return unproject(face.kps.astype(np.float64), np.array(z), vm.astype(np.float64), f, W, H).astype(np.float32)


def match_pose(kp3d, fr, kps2d, yaw_range=(-60, 60), pitch_range=(-25, 25), step=2.5):
    """Head pose (yaw, pitch) whose projected 3D keypoints best match the photo keypoints
    after a similarity alignment (so only the relative layout of eyes / nose / mouth matters)."""
    best = (1e9, 0.0, 0.0)
    iod = np.linalg.norm(kps2d[0] - kps2d[1])
    for yaw in np.arange(yaw_range[0], yaw_range[1] + 1e-6, step):
        for pitch in np.arange(pitch_range[0], pitch_range[1] + 1e-6, step):
            vm, f = head_camera(fr, yaw, pitch)
            p = project(kp3d, vm, f, 512, 512)
            e = nme_sim_aligned(p, kps2d, iod)
            if e < best[0]:
                best = (e, float(yaw), float(pitch))
    return dict(yaw=best[1], pitch=best[2], kp_err=best[0])


def pose_calibration(g, fr, app, W=512):
    """insightface's head-pose estimate on renders at known camera angles -> linear map back to camera angles.
    Using the same estimator on photo and renders cancels its bias; works regardless of sign conventions."""
    f = 1300.0 * W / 512
    obs = {}
    for yaw, pitch in [(-20, 0), (0, 0), (20, 0), (0, -12), (0, 12)]:
        vm, _ = head_camera(fr, yaw, pitch, f=f)
        with torch.no_grad():
            img = render(g, vm, f, W, W)
        face = biggest(app.get(to_bgr(img[0])))
        if face is None or getattr(face, "pose", None) is None:
            return None
        obs[(yaw, pitch)] = (float(face.pose[1]), float(face.pose[0]))   # insightface pose = [pitch, yaw, roll]
    ay, by = np.polyfit([-20, 0, 20], [obs[(y, 0)][0] for y in (-20, 0, 20)], 1)
    ap, bp = np.polyfit([-12, 0, 12], [obs[(0, p)][1] for p in (-12, 0, 12)], 1)
    if abs(ay) < 0.3 or abs(ap) < 0.2:
        return None
    return dict(ay=float(ay), by=float(by), ap=float(ap), bp=float(bp))


def pose_from_photo(face, cal, kp3d=None, fr=None):
    """Camera (yaw, pitch) that reproduces the photo's head pose; falls back to keypoint matching."""
    if cal is not None and getattr(face, "pose", None) is not None:
        yaw = (float(face.pose[1]) - cal["by"]) / cal["ay"]
        pitch = (float(face.pose[0]) - cal["bp"]) / cal["ap"]
        return dict(yaw=float(np.clip(yaw, -60, 60)), pitch=float(np.clip(pitch, -25, 25)), method="insightface-pose")
    mp = match_pose(kp3d, fr, face.kps, pitch_range=(-10, 10)); mp["method"] = "kp-search"
    return mp


def triangulate_keypoints(g, fr, app, W=512, yaws=(-30, -15, 0, 15, 30), pitches=(0,)):
    """3D face keypoints by linear triangulation (DLT) of insightface's 5 keypoints detected in renders at
    several yaws. Returns (kp3d (5,3), mean reprojection error / inter-ocular distance) or (None, None)."""
    f = 1300.0 * W / 512
    K = intrinsics(f, W, W).astype(np.float64)
    Ps, obs = [], []
    for pitch in pitches:
        for yaw in yaws:
            vm, _ = head_camera(fr, yaw, pitch, f=f)
            with torch.no_grad():
                img = render(g, vm, f, W, W)
            face = biggest(app.get(to_bgr(img[0])))
            if face is None:
                continue
            Ps.append(K @ vm[:3].astype(np.float64)); obs.append(face.kps.astype(np.float64) + 0.5)   # gsplat px
    if len(Ps) < 3:
        return None, None
    X = []
    for k in range(5):
        A = []
        for P, o in zip(Ps, obs):
            u, v = o[k]
            A += [u * P[2] - P[0], v * P[2] - P[1]]
        _, _, Vt = np.linalg.svd(np.asarray(A))
        X.append(Vt[-1, :3] / Vt[-1, 3])
    X = np.asarray(X)
    errs = []
    for P, o in zip(Ps, obs):
        Xh = np.c_[X, np.ones(5)] @ P.T
        p = Xh[:, :2] / Xh[:, 2:]
        errs.append(np.linalg.norm(p - o, axis=1).mean() / np.linalg.norm(o[0] - o[1]))
    return X.astype(np.float32), float(np.mean(errs))

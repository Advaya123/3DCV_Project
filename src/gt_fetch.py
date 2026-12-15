"""PS1 3D-ground-truth benchmark: prepare scans and render the single input photo LHM sees.

Sources
  * MGN digital wardrobe (Bhatnagar et al., ICCV'19; MPI, non-commercial research licence): 96 real textured
    scans with a registered SMPL+D mesh whose UV-space segmentation gives every scan point a garment label
    (upper clothes / pants / skin / hair / shoes). Faces in MGN textures are blurred for anonymity, so MGN is used
    for body geometry, appearance and per-garment labels, not for face identity.
  * Optional: any textured full-body scans (.glb/.gltf/.obj) found under --user_roots, e.g. the free CC-BY
    RenderPeople / deep3dstudio scans from Sketchfab. These have real faces and are used for identity vs ground truth.

For every scan: normalise (metres, +y up, feet at 0, facing +z), save the mesh, and render the input photo with a
pinhole whose focal equals Multi-HMR's effective focal (gt_common.MHMR_F * W), so LHM's own pose estimate lives in
the input camera frame. Writes <out>/<name>/{mesh.npz, tex.jpg, meta.json, input.jpg} and <out>/testset_gt.csv.
"""
import os, sys, json, csv, glob, math, argparse, zipfile, io, re, contextlib
import numpy as np
import torch
import cv2
from PIL import Image

from common import dev, look_at, face_app, biggest, to_bgr
from gt_common import (load_scan, normalise, rot_y, surfels, render_full, MHMR_F, MGN_PALETTE, load_obj)

MGN_FILES = ["scan.obj", "scan_tex.jpg", "smpl_registered.obj", "segmentation.png"]


def mgn_reg_labels(reg_obj, seg_png):
    """Label per registered-mesh vertex: majority over its face corners of the UV segmentation colour."""
    V, VT, F, FT, _ = load_obj(reg_obj)
    seg = np.array(Image.open(seg_png).convert("RGB"))
    H, W = seg.shape[:2]
    uv = VT[FT.reshape(-1)]
    px = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); py = np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1)
    col = seg[py, px]
    keys = list(MGN_PALETTE)
    pal = np.array(keys)
    lab_c = np.array([MGN_PALETTE[keys[i]] for i in ((col[:, None, :].astype(int) - pal[None]) ** 2).sum(-1).argmin(1)])
    vid = F.reshape(-1)
    cnt = np.zeros((len(V), 6), np.int64)
    np.add.at(cnt, (vid, lab_c), 1)
    lab = cnt.argmax(1)
    lab[cnt.sum(1) == 0] = 0
    return V, lab


def head_view_score(g, center, app, yaw, W=512, f=800.0, dist=0.6):
    d = np.array([math.sin(math.radians(yaw)), 0.0, math.cos(math.radians(yaw))])
    vm = look_at(center + dist * d, center, (0, 1, 0))
    with torch.no_grad():
        rgb, _, _ = render_full(g, vm, f, W)
    ff = biggest(app.get(to_bgr(rgb[0])))
    if ff is None:
        return 0.0, None
    k = ff.kps                                                 # frontal: nose between the eyes
    sym = 1.0 - min(1.0, abs((k[2, 0] - (k[0, 0] + k[1, 0]) / 2)) / max(1.0, abs(k[1, 0] - k[0, 0])))
    return float(ff.det_score) * (0.5 + 0.5 * sym), rgb[0]


def find_front(V, F, UV, tex, app, labels_reg=None, reg_V=None):
    """Returns (rotation about y (deg) that makes the person face +z, flip (bool), method)."""
    H = V[:, 1].max()
    if labels_reg is not None:                                 # MGN: the face is skin, the back of the head is hair
        top = reg_V[:, 1] > 0.86 * H
        sk = top & (labels_reg == 3)
        if sk.sum() > 30 and top.sum() > 100:
            d = reg_V[sk].mean(0) - reg_V[top].mean(0)
            if np.hypot(d[0], d[2]) > 0.01:
                return -math.degrees(math.atan2(d[0], d[2])), False, "labels"
    def build(flip):
        Vf = V.copy()
        if flip:                                               # 180 deg about x: upside-down exports
            Vf[:, 1] = Vf[:, 1].max() - Vf[:, 1]; Vf[:, 2] = -Vf[:, 2]
        Vt = torch.as_tensor(Vf, device=dev, dtype=torch.float32)
        g = surfels(Vt, torch.as_tensor(F, device=dev), torch.as_tensor(UV, device=dev, dtype=torch.float32), tex,
                    n_body=300_000, n_head=400_000)
        top = Vf[:, 1] > 0.88 * Vf[:, 1].max()
        c = Vf[top].mean(0) if top.sum() > 10 else np.array([0, Vf[:, 1].max() - 0.12, 0])
        return g, c

    best = (0.0, 0, False)
    for flip in (False, True):
        g, c = build(flip)
        for yaw in range(0, 360, 30):
            s, _ = head_view_score(g, c, app, yaw)
            if s > best[0]:
                best = (s, yaw, flip)
        del g
        if best[0] > 0.6:
            break
    if best[0] == 0:
        return 0.0, False, "default (no face found)"
    s0, y0, flip = best
    g, c = build(flip)
    yb = y0
    for dy in (-20, -10, 10, 20):                              # refine to 10 deg
        s, _ = head_view_score(g, c, app, y0 + dy)
        if s > s0:
            s0, yb = s, y0 + dy
    del g
    return -float(yb), flip, f"face-detect ({s0:.2f})"


def prepare(name, scan_path, out, app, W, reg=None, source="", note=""):
    od = f"{out}/{name}"; os.makedirs(od, exist_ok=True)
    if os.path.exists(f"{od}/meta.json"):
        return json.load(open(f"{od}/meta.json"))
    sc = load_scan(scan_path)
    gltf = scan_path.lower().endswith((".glb", ".gltf"))            # glTF is +y-up by spec
    V, info = normalise(sc["V"], up_axis=1 if (reg is not None or gltf) else None)
    tex = sc["tex"]
    if max(tex.size) > 4096:
        tex = tex.resize((tex.size[0] * 4096 // max(tex.size), tex.size[1] * 4096 // max(tex.size)), Image.BILINEAR)
    tex_t = torch.as_tensor(np.asarray(tex, np.float32) / 255.0, device=dev).permute(2, 0, 1).contiguous()
    reg_V = reg_L = None
    if reg is not None:
        rv, reg_L = mgn_reg_labels(*reg)
        reg_V = (rv @ np.asarray(info["R"]).T) * info["scale"] - np.asarray(info["offset"])
    yaw, flip, how = find_front(V, sc["F"], sc["UV"], tex_t, app, reg_L, reg_V)
    def tf(X):
        X = X.copy()
        if flip:
            X[:, 1] = V[:, 1].max() - X[:, 1]; X[:, 2] = -X[:, 2]
        return X @ rot_y(yaw).T
    V2 = tf(V)
    c = np.array([(V2[:, 0].max() + V2[:, 0].min()) / 2, V2[:, 1].min(), (V2[:, 2].max() + V2[:, 2].min()) / 2])
    V2 -= c
    if reg_V is not None:
        reg_V = tf(reg_V) - c
    Hb = float(V2[:, 1].max())
    np.savez_compressed(f"{od}/mesh.npz", V=V2.astype(np.float32), F=sc["F"].astype(np.int32),
                        UV=sc["UV"].astype(np.float32),
                        **({} if reg_V is None else dict(reg_V=reg_V.astype(np.float32), reg_L=reg_L.astype(np.uint8))))
    tex.save(f"{od}/tex.jpg", quality=95)

    # input photo: front view, Multi-HMR focal, body ~80 % of the image height
    f = MHMR_F * W
    d = Hb * MHMR_F / 0.80
    eye = np.array([0.0, 0.5 * Hb, d]); tgt = np.array([0.0, 0.5 * Hb, 0.0])
    vm = look_at(eye, tgt, (0, 1, 0))
    g = surfels(torch.as_tensor(V2, device=dev, dtype=torch.float32), torch.as_tensor(sc["F"], device=dev),
                torch.as_tensor(sc["UV"], device=dev, dtype=torch.float32), tex_t)
    with torch.no_grad():
        rgb, a, _ = render_full(g, vm, f, W)
    os.makedirs(f"{out}/inputs", exist_ok=True)
    inp = f"{out}/inputs/{name}.jpg"                       # unique names: LHM names its output after the file
    cv2.imwrite(inp, to_bgr(rgb[0]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = dict(name=name, source=source, note=note, scan=os.path.basename(scan_path), height=Hb,
                front_method=how, front_yaw=yaw, flipped=flip, norm=info,
                cam=dict(viewmat=vm.tolist(), f=f, W=W), n_vertices=int(len(V2)), n_faces=int(len(sc["F"])),
                has_labels=reg_V is not None, input=inp)
    json.dump(meta, open(f"{od}/meta.json", "w"), indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mgn_zip", default=None, help="local Multi-Garmentdataset.zip")
    ap.add_argument("--n_mgn", type=int, default=24)
    ap.add_argument("--user_roots", default="/kaggle/input")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--ins_root", default="/tmp/lhm/insightface")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        app = face_app(a.ins_root)
    rows = []

    # ---- MGN
    z = None
    if a.mgn_zip and os.path.exists(a.mgn_zip):
        try:
            z = zipfile.ZipFile(a.mgn_zip)
        except zipfile.BadZipFile:
            print("WARNING: the MGN zip is incomplete (download interrupted?) - delete it and re-run this cell")
    if z is not None:
        ids = sorted({n.split("/")[1] for n in z.namelist() if n.endswith("/scan.obj")})
        pick = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.n_mgn, len(ids))).round().astype(int)]
        raw = f"{a.out}/_raw_mgn"
        for sid in pick:
            rd = f"{raw}/{sid}"; os.makedirs(rd, exist_ok=True)
            for fn in MGN_FILES:
                if not os.path.exists(f"{rd}/{fn}"):
                    open(f"{rd}/{fn}", "wb").write(z.read(f"Multi-Garment_dataset/{sid}/{fn}"))
            name = f"gt_mgn_{sid}"
            try:
                m = prepare(name, f"{rd}/scan.obj", a.out, app, a.res, reg=(f"{rd}/smpl_registered.obj", f"{rd}/segmentation.png"),
                            source="MGN", note="MGN digital wardrobe (MPI), faces blurred")
                rows.append(dict(name=name, set="GT_mgn", gender="", input=m["input"], heldout=""))
                print(f"{name}: height {m['height']:.2f} m, front by {m['front_method']}", flush=True)
            except Exception as e:
                print(f"{name}: FAILED ({type(e).__name__}: {e})", flush=True)

    # ---- user scans (real faces)
    seen = set()
    for root in a.user_roots.split(","):
        for p in sorted(glob.glob(f"{root}/**/*", recursive=True)):
            if not p.lower().endswith((".glb", ".gltf", ".obj")) or "Multi-Garment" in p or "/_raw_mgn/" in p:
                continue
            if p.lower().endswith(".obj") and os.path.getsize(p) < 100_000:
                continue
            stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(p))[0]).strip("_")[:40]
            name = f"gt_scan_{stem}"
            if name in seen:
                continue
            seen.add(name)
            try:
                m = prepare(name, p, a.out, app, a.res, source="user", note=p)
                rows.append(dict(name=name, set="GT_scan", gender="", input=m["input"], heldout=""))
                print(f"{name}: height {m['height']:.2f} m, front by {m['front_method']}", flush=True)
            except Exception as e:
                print(f"{name}: FAILED ({type(e).__name__}: {e})", flush=True)

    with open(f"{a.out}/testset_gt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "set", "gender", "input", "heldout"]); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} ground-truth subjects -> {a.out}/testset_gt.csv")
    # contact sheet
    ims = [cv2.resize(cv2.imread(r["input"]), (192, 192)) for r in rows[:48]]
    if ims:
        while len(ims) % 8:
            ims.append(np.full_like(ims[0], 255))
        sheet = np.vstack([np.hstack(ims[i:i + 8]) for i in range(0, len(ims), 8)])
        cv2.imwrite(f"{a.out}/inputs_sheet.jpg", sheet)


if __name__ == "__main__":
    main()

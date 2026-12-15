"""Track A evaluation without 3D ground truth (PS1 in-the-wild protocol), plus held-out real views.

For every subject in testset.csv and its Gaussians (<ply_dir>/<name>.ply):
  * yaw sweep at pitch 0: 0, +-15, +-30 (the views Stage 2 trains on) and +-45 (never trained on);
  * pose-matched view: the camera reproduces the head pose of the input photo
    (insightface 3D head pose, calibrated on renders of the same model so estimator bias cancels);
  * held-out real view (Set A only): the camera reproduces the head pose of a *second, real photo of the
    same person from another angle*, and identity is compared against that photo.
Metrics: identity cosine with AdaFace IR-101 (WebFace12M) and insightface ArcFace (w600k_r50) -- neither is
used for training; face detection rate; 106-point landmark NME (similarity-aligned, / inter-ocular distance)
at the pose-matched and held-out views; cross-view consistency (mean pairwise AdaFace cosine between the
sweep renders); LPIPS-Alex between masked aligned face crops at the pose-matched view; rendering FPS.
Robustness checks (is the identity gain real, or texture that only face networks respond to?):
  * ada_blur: AdaFace cosine after a Gaussian blur (sigma 2 px on the 112 px crop) of *both* render and photo --
    stronger than any blur used in training; fine-scale texture is removed, shape / tone / layout remain;
  * mbf: cosine under insightface MobileFaceNet (w600k_mbf), an architecture unrelated to the training network;
  * speckle: colour-speckle index of the aligned face tile (fine-scale chroma / luminance energy, no network);
    photo_speckle in the per-image table is the same index on the real photo.

Baseline run (no --cameras): finds each model's head frame, triangulates 3D face keypoints and solves the
matched poses, and saves them to <out>/<tag>_cameras.json. Refined runs pass --cameras <that file>, so
every method is scored on exactly the same cameras.
"""
import argparse, csv, json, os, sys, time, itertools, contextlib, io
import numpy as np, cv2, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def to_np(x):
    return {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in x.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply_dir", required=True); ap.add_argument("--testset", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="baseline")
    ap.add_argument("--cameras", default=None)
    ap.add_argument("--cache", default="/tmp/lhm/face_models"); ap.add_argument("--ins_root", default="/tmp/lhm/insightface")
    ap.add_argument("--yaws", default="0,15,-15,30,-30,45,-45"); ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--video", action="store_true"); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    W = a.res; FOC = 1300.0 * W / 512
    yaws = [float(y) for y in a.yaws.split(",")]
    os.makedirs(f"{a.out}/views", exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        app = face_app(a.ins_root)
        ada = load_cvlface("minchul/cvlface_adaface_ir101_webface12m", a.cache)
    mbf = load_mbf(a.ins_root)
    BLUR_EVAL = 2.0
    try:
        import lpips
        with contextlib.redirect_stdout(io.StringIO()):
            lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    except Exception as e:
        print("LPIPS unavailable:", e); lp = None
    mask = torch.tensor(face_region_mask(112, 0.0), device=dev)

    def ada_vec(crop_rgb):
        with torch.no_grad():
            return embed(ada, torch.tensor(crop_rgb, device=dev).permute(2, 0, 1)[None])[0].cpu().numpy()

    def ada_blur_vec(crop_rgb):
        return ada_vec(cv2.GaussianBlur(crop_rgb, (0, 0), BLUR_EVAL))

    def mbf_vec(crop_rgb):
        return mbf(crop_rgb) if mbf is not None else None

    def tile160(crop_rgb):
        return cv2.resize(cv2.cvtColor((crop_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (160, 160))

    def lpips_masked(c1, c2):
        if lp is None:
            return np.nan
        t = lambda c: torch.tensor(c, device=dev).permute(2, 0, 1)[None] * mask + 0.5 * (1 - mask)
        with torch.no_grad():
            return float(lp(t(c1) * 2 - 1, t(c2) * 2 - 1))

    subjects = list(csv.DictReader(open(a.testset)))
    if a.only:
        subjects = [s for s in subjects if s["name"] in a.only.split(",")]
    cams = json.load(open(a.cameras)) if a.cameras else {}
    new_cams, rows, per_img = {}, [], []
    t_all = time.time()
    for s in subjects:
        n_rows, n_img = len(rows), len(per_img)
        try:
            name = s["name"]; ply = f"{a.ply_dir}/{name}.ply"
            if not os.path.exists(ply):
                print("no .ply for", name); continue
            if a.cameras and name not in cams:
                print("no baseline cameras for", name); continue
            photo = cv2.imread(s["input"]); fp = biggest(app.get(photo))
            if fp is None:
                print("no face in input photo", name); continue
            crop_in = crop_photo(photo, fp.kps); e_ada_in = ada_vec(crop_in); e_arc_in = fp.normed_embedding
            e_adab_in = ada_blur_vec(crop_in); e_mbf_in = mbf_vec(crop_in)
            iod_in = float(np.linalg.norm(fp.kps[0] - fp.kps[1]))
            hp = None
            if s.get("heldout"):
                hphoto = cv2.imread(s["heldout"]); hp = biggest(app.get(hphoto))
                if hp is not None:
                    crop_ho = crop_photo(hphoto, hp.kps); e_ada_ho = ada_vec(crop_ho); e_arc_ho = hp.normed_embedding
                    e_adab_ho = ada_blur_vec(crop_ho); e_mbf_ho = mbf_vec(crop_ho)
            raw = load_raw(ply); g = to_render(raw); xyz = raw["xyz"]

            if name in cams:
                c = cams[name]
                fr = dict(up=np.array(c["up"], np.float32), fwd=np.array(c["fwd"], np.float32),
                          center=np.array(c["center"], np.float32), height=c["height"])
                kp3d = np.array(c["kp3d"], np.float32); pose_in = c["pose_in"]; pose_ho = c.get("pose_ho")
            else:
                best = None                                   # which axis is up / which way the body faces
                for up, fwd in CANDIDATES:
                    fr = head_frame(xyz, up, fwd); vm, _ = head_camera(fr, 0, f=FOC)
                    with torch.no_grad():
                        ff = biggest(app.get(to_bgr(render(g, vm, FOC, W, W)[0])))
                    if ff is not None and (best is None or ff.det_score > best[1]):
                        best = (fr, ff.det_score)
                if best is None:
                    print("no face in any render of", name); continue
                fr = best[0]
                kp3d, kp_err = triangulate_keypoints(g, fr, app, W)
                if kp3d is None:
                    print("could not triangulate face keypoints for", name); continue
                cal = pose_calibration(g, fr, app, W)
                pose_in = pose_from_photo(fp, cal, kp3d, fr)
                pose_ho = pose_from_photo(hp, cal, kp3d, fr) if hp is not None else None
                new_cams[name] = dict(up=fr["up"].tolist(), fwd=fr["fwd"].tolist(), center=fr["center"].tolist(),
                                      height=fr["height"], kp3d=kp3d.tolist(), kp_reproj_err=kp_err,
                                      pose_in=pose_in, pose_ho=pose_ho, calib=cal,
                                      photo_kps=fp.kps.tolist(), heldout_kps=(hp.kps.tolist() if hp is not None else None),
                                      n_gaussians=int(xyz.shape[0]))

            views = [(f"yaw{int(y):+d}", y, 0.0) for y in yaws] + [("matched", pose_in["yaw"], pose_in["pitch"])]
            if pose_ho is not None and hp is not None:
                views.append(("heldout", pose_ho["yaw"], pose_ho["pitch"]))
            vms = np.stack([head_camera(fr, y, p, f=FOC)[0] for _, y, p in views])
            with torch.no_grad():
                imgs = render(g, vms, FOC, W, W)
            strip = [tile160(crop_in)]
            sweep_emb, rec = [], dict(image=name, set=s["set"], n_gaussians=int(xyz.shape[0]),
                                      photo_speckle=speckle_index(strip[0])[0])
            for (label, y, p), img in zip(views, imgs):
                bgr = to_bgr(img); cv2.imwrite(f"{a.out}/views/{name}_{label}.png", bgr)
                ff = biggest(app.get(bgr))
                r = dict(image=name, set=s["set"], view=label, yaw=round(y, 2), pitch=round(p, 2), detected=ff is not None,
                         adaface=np.nan, arcface=np.nan, nme=np.nan, lpips=np.nan,
                         ada_blur=np.nan, mbf=np.nan, speckle=np.nan)
                if ff is not None:
                    crop = crop_photo(bgr, ff.kps); e = ada_vec(crop)
                    ho = label == "heldout"
                    ref_ada, ref_arc = (e_ada_ho, e_arc_ho) if ho else (e_ada_in, e_arc_in)
                    r["adaface"] = float(e @ ref_ada); r["arcface"] = float(ff.normed_embedding @ ref_arc)
                    r["ada_blur"] = float(ada_blur_vec(crop) @ (e_adab_ho if ho else e_adab_in))
                    e_m = mbf_vec(crop); ref_m = e_mbf_ho if ho else e_mbf_in
                    if e_m is not None and ref_m is not None:
                        r["mbf"] = float(e_m @ ref_m)
                    if label.startswith("yaw"):
                        sweep_emb.append(e)
                    if label == "matched":
                        if fp.landmark_2d_106 is not None and ff.landmark_2d_106 is not None:
                            r["nme"] = nme_sim_aligned(ff.landmark_2d_106, fp.landmark_2d_106, iod_in)
                        r["lpips"] = lpips_masked(crop, crop_in)
                    if label == "heldout" and hp.landmark_2d_106 is not None and ff.landmark_2d_106 is not None:
                        r["nme"] = nme_sim_aligned(ff.landmark_2d_106, hp.landmark_2d_106, float(np.linalg.norm(hp.kps[0] - hp.kps[1])))
                    tile = tile160(crop)
                    r["speckle"] = speckle_index(tile)[0]
                else:
                    tile = np.zeros((160, 160, 3), np.uint8)
                if label == "heldout":
                    strip.append(tile160(crop_ho))
                strip.append(tile); rows.append(r)
            cv2.imwrite(f"{a.out}/views/{name}_strip.png", cv2.hconcat(strip))
            rec["view_consistency"] = (float(np.mean([u @ v for u, v in itertools.combinations(sweep_emb, 2)]))
                                       if len(sweep_emb) > 1 else np.nan)
            if hp is not None:
                rec["real_real_adaface"] = float(e_ada_in @ e_ada_ho)
                rec["real_real_arcface"] = float(e_arc_in @ e_arc_ho)
                rec["real_real_ada_blur"] = float(e_adab_in @ e_adab_ho)
                rec["real_real_mbf"] = float(e_mbf_in @ e_mbf_ho) if e_mbf_in is not None and e_mbf_ho is not None else np.nan
            # rendering speed (single 512x512 view, whole body model)
            vm0 = head_camera(fr, 0, f=FOC)[0]
            with torch.no_grad():
                render(g, vm0, FOC, W, W)
                if g["means"].is_cuda: torch.cuda.synchronize()
                t = time.time(); n = 50 if g["means"].is_cuda else 2
                for _ in range(n):
                    render(g, vm0, FOC, W, W)
                if g["means"].is_cuda: torch.cuda.synchronize()
            rec["fps"] = n / (time.time() - t)
            per_img.append(rec)
            if a.video:                                      # full-body turntable for the report / demo
                up, fwd = fr["up"], fr["fwd"]; lat = np.cross(up, fwd); bc = np.median(xyz, 0)
                frames = []
                for k in range(36):
                    yy = np.deg2rad(k * 10); d = np.cos(yy) * fwd + np.sin(yy) * lat
                    vm = look_at(bc + 2.0 * fr["height"] * d, bc, up)
                    with torch.no_grad():
                        frames.append((render(g, vm, 870.0 * W / 512, W, W)[0].cpu().numpy() * 255).astype(np.uint8))
                import imageio
                imageio.mimsave(f"{a.out}/views/{name}_turntable.mp4", frames, fps=12)
            print(f"{name}: ada@0 {rows[-len(views)]['adaface']:.3f}  matched {[r for r in rows[-len(views):] if r['view']=='matched'][0]['adaface']:.3f}"
                  + (f"  heldout {rows[-1]['adaface']:.3f} (real-real {rec['real_real_adaface']:.3f})" if views[-1][0] == "heldout" else ""))
        except Exception:                        # one bad subject must not lose the whole run
            import traceback
            print("FAILED on", s["name"], "\n" + traceback.format_exc(), flush=True)
            del rows[n_rows:], per_img[n_img:]; new_cams.pop(s["name"], None)
            continue

    def write(path, rs):
        if rs:
            keys = list(dict.fromkeys(k for r in rs for k in r))
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rs)
    write(f"{a.out}/{a.tag}_per_view.csv", rows); write(f"{a.out}/{a.tag}_per_image.csv", per_img)
    if new_cams:
        json.dump(new_cams, open(f"{a.out}/{a.tag}_cameras.json", "w"), indent=1)
    print(f"[{a.tag}] {len(per_img)} subjects evaluated in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()

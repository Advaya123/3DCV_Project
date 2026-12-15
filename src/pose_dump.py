"""Save LHM's own SMPL-X estimate for every input photo.

LHM's PoseEstimator runs Multi-HMR on the photo but keeps only the body shape (betas); the pose, translation and
posed vertices are thrown away. We call the same estimator on the same photo and record Multi-HMR's full output
(rotvec, shape, expression, transl, v3d, j3d, j2d), so the canonical avatar can be posed like the photo.
Run from LHM's repository root. Writes <out>/<name>.npz (numeric arrays only).
"""
import os, sys, csv, argparse
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lhm_dir", required=True); ap.add_argument("--testset", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.chdir(a.lhm_dir); sys.path.insert(0, a.lhm_dir)
    from engine.pose_estimation.pose_estimator import PoseEstimator
    pe = PoseEstimator("./pretrained_models/human_model_files/", device="cuda")
    model, cap = pe.mhmr_model, {}

    def hooked(*args, **kw):
        out = model(*args, **kw); cap["out"] = out
        return out

    pe.mhmr_model = hooked
    n_ok = 0
    for s in csv.DictReader(open(a.testset)):
        cap.clear()
        try:
            res = pe(s["input"])
        except Exception as e:
            print(s["name"], "FAILED", type(e).__name__, e); continue
        humans = cap.get("out") or []
        if len(humans) == 0:
            print(s["name"], "no human detected"); continue
        h = humans[0] if len(humans) == 1 else max(humans, key=lambda d: float(d.get("scores", torch.zeros(1)).max()))
        arr = {k: v.detach().float().cpu().numpy() for k, v in h.items() if torch.is_tensor(v)}
        arr["n_humans"] = np.array(len(humans)); arr["is_full_body"] = np.array(bool(getattr(res, "is_full_body", True)))
        np.savez(f"{a.out}/{s['name']}.npz", **arr)
        if n_ok == 0:
            print("Multi-HMR output keys:", {k: tuple(v.shape) for k, v in arr.items()})
        n_ok += 1
    print(f"{n_ok} pose estimates saved to {a.out}")


if __name__ == "__main__":
    main()

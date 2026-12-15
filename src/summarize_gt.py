"""Tables and figures for the 3D-ground-truth benchmark (merges the gt_eval.py shards)."""
import os, sys, glob, argparse
os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd
import cv2

NAMES = {"baseline": "LHM-MINI (baseline)", "full": "Ours-base", "robust_no_lowpass": "Ours-base + res. EOT",
         "robust": "Ours-robust", "tv": "Ours-TV (w=1)", "tv_strong": "Ours-TV (w=4)"}
UNSEEN = lambda d: (d["yaw"].abs() >= 45) | (d["pitch"] != 0)      # head views far from every training view
SETS = {"GT_scan": "real-face scans", "GT_mgn": "MGN scans (faces blurred)"}
VARIANTS = {"front_only": "front view only", "no_smooth": "multi-view, no smoothing", "plain_smooth": "+ graph smoothing",
            "color_smooth": "+ colour-aware smoothing", "ours": "+ stray removal (ours)"}


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) < 3:
        return x.mean(), np.nan, np.nan
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, d=3):
    m, lo, hi = t
    if np.isnan(m):
        return "–"
    return f"{m:.{d}f}" if np.isnan(lo) else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def table(df, key, rows, cols, ref=None, d=3, labels=None):
    """Mean [95% CI] per row; if ref is given, also paired differences row - ref."""
    out = []
    for r in rows:
        sub = df[df[key] == r]
        if sub.empty:
            continue
        line = {"": (labels or {}).get(r, r), "n": sub["name"].nunique()}
        for c, dd in cols:
            line[c] = fmt(boot(sub.groupby("name")[c].mean()), dd)
        out.append(line)
        if ref is not None and r != ref:
            a = df[df[key] == r].groupby("name")[[c for c, _ in cols]].mean()
            b = df[df[key] == ref].groupby("name")[[c for c, _ in cols]].mean()
            j = a.join(b, rsuffix="_ref", how="inner")
            dl = {"": f"  Δ vs {(labels or {}).get(ref, ref)}", "n": len(j)}
            for c, dd in cols:
                dl[c] = fmt(boot(j[c] - j[c + "_ref"]), dd)
            out.append(dl)
    return pd.DataFrame(out).to_markdown(index=False) if out else "(no data)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    load = lambda t: pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{a.eval_dir}/{t}_shard*.csv"))],
                               ignore_index=True) if glob.glob(f"{a.eval_dir}/{t}_shard*.csv") else pd.DataFrame()
    body, head, hv, gar = load("body"), load("head"), load("head_views"), load("garments")
    if not hv.empty and not head.empty:          # identity at the unseen views (|yaw| >= 45 or pitch +-20)
        u = hv[UNSEEN(hv)].groupby(["name", "method"])[["id_ada", "id_arc"]].mean()
        u.columns = ["id_ada_unseen", "id_arc_unseen"]
        head = head.merge(u.reset_index(), on=["name", "method"], how="left")
    for df, n in ((body, "body"), (head, "head"), (hv, "head_views"), (gar, "garments")):
        if not df.empty:
            df.to_csv(f"{a.out}/gt_{n}.csv", index=False)
    meths = [m for m in NAMES if not body.empty and m in set(body["method"])]
    L = ["# 3D ground-truth benchmark (PS1 Sec. 1.5, 'with 3D ground truth')", ""]
    L += ["Protocol: LHM's canonical avatar is posed with LHM's own SMPL-X estimate (Multi-HMR) and aligned to the scan "
          "with one similarity ICP (computed on the baseline, applied to every method). Body: Chamfer / P2S (cm), "
          "normal error from depth-derived normal maps at 4 views, silhouette IoU, PSNR/SSIM/LPIPS at those views and "
          "at the input view. Head: per-method rigid+scale ICP of the head region (NoW-style), head Chamfer / P2S (mm), "
          "renders at 11 head views vs. the scan's renders: PSNR/SSIM/LPIPS and identity similarity (AdaFace IR-101 "
          "WebFace12M; insightface ArcFace R50; neither is used in training). Mean [95% bootstrap CI]; Δ rows are paired "
          "differences against the baseline.", ""]
    if not body.empty:
        diag = body[body["method"] == meths[0]]
        L += ["## Alignment diagnostics (per subject, median)", "",
              f"- subjects: {diag['name'].nunique()} ({', '.join(f'{SETS.get(k, k)}: {v}' for k, v in diag.groupby('set')['name'].nunique().items())})",
              f"- ICP scale {diag['scale'].median():.3f} (range {diag['scale'].min():.3f}-{diag['scale'].max():.3f}), "
              f"residual RMS {diag['align_rms_cm'].median():.2f} cm"
              + (f", two-way distance {diag['align_sym_cm'].median():.2f} cm (max {diag['align_sym_cm'].max():.2f}; "
                 f"{int((diag['align_sym_cm'] > 5).sum())} subject(s) above 5 cm)" if 'align_sym_cm' in diag else ""),
              f"- our SMPL-X skinning vs Multi-HMR's own vertices: {diag['mhmr_fit_mm'].median():.1f} mm",
              f"- LHM canonical Gaussians vs SMPL-X T-pose (median distance): {diag['canon_median_mm'].median():.1f} mm", ""]
    bc = [("chamfer_cm", 2), ("p2s_cm", 2), ("normal_deg", 1), ("normal_l2", 3), ("iou_input", 3), ("iou_views", 3),
          ("psnr_views", 2), ("ssim_views", 3), ("lpips_views", 3)]
    hc = [("head_chamfer_mm", 1), ("head_p2s_mm", 1), ("psnr", 2), ("ssim", 3), ("lpips", 3), ("id_ada", 3),
          ("id_ada_novel", 3), ("id_arc", 3), ("id_arc_novel", 3), ("det_rate", 2)]
    hc += [(c, 3) for c in ("id_ada_unseen", "id_arc_unseen", "speckle") if c in head]
    for st in [s for s in SETS if not body.empty and s in set(body["set"])] + ["all"]:
        b = body if st == "all" else body[body["set"] == st]
        h = head if st == "all" else head[head["set"] == st]
        if b.empty:
            continue
        L += [f"## {SETS.get(st, 'all scans')}: whole body", "", table(b, "method", meths, bc, "baseline", labels=NAMES), ""]
        L += [f"## {SETS.get(st, 'all scans')}: head", "", table(h, "method", meths, hc, "baseline", labels=NAMES), ""]
        if "speckle_gt" in h and h["speckle_gt"].notna().any():
            L += [f"Speckle index of the scans' own face renders: {fmt(boot(h.groupby('name')['speckle_gt'].mean()))} "
                  "(lower = cleaner; id_*_unseen = views with |yaw| >= 45 or pitch +-20, never trained on).", ""]
        alt = [m for m in ("full", "robust", "tv", "tv_strong") if m in meths]
        if "full" in alt and len(alt) > 1:
            tc = [(c, d) for c, d in (("speckle", 3), ("id_ada_unseen", 3), ("id_arc_unseen", 3), ("psnr", 2),
                                      ("lpips", 3), ("head_p2s_mm", 1)) if c in h]
            L += [f"## {SETS.get(st, 'all scans')}: speckle / identity trade-off (paired Δ vs Ours-base)", "",
                  table(h, "method", alt, tc, "full", labels=NAMES), ""]
    if not hv.empty:
        for st in [s for s in SETS if s in set(hv["set"])]:
            v = hv[(hv["set"] == st) & (hv["pitch"] == 0)]
            pv = v.groupby(["method", "yaw"])["id_ada"].mean().unstack("yaw")
            pv.index = [NAMES.get(i, i) for i in pv.index]
            L += [f"## Identity vs. ground truth by yaw ({SETS[st]}), AdaFace", "", pv.round(3).to_markdown(), ""]
    if not gar.empty:
        gar["miou"] = gar[["iou_upper", "iou_lower"]].mean(1)
        vs = [v for v in VARIANTS if v in set(gar["variant"])]
        gc = [("iou_upper", 3), ("iou_lower", 3), ("miou", 3), ("acc", 3), ("cd_upper_cm", 2), ("cd_lower_cm", 2)]
        L += ["## Track B: garment layers vs. ground-truth scan labels (MGN)", "",
              "Each scan point takes the layer of the nearest avatar Gaussian; IoU per garment over the scan surface; "
              "CD = Chamfer distance between the avatar's garment layer and the scan's garment (cm).", "",
              table(gar, "variant", vs, gc, "front_only", labels=VARIANTS), ""]
        if "acc_hidden" in gar:
            gar["miou_hidden"] = gar[["iou_upper_hidden", "iou_lower_hidden"]].mean(1)
            gh = [("iou_upper_hidden", 3), ("iou_lower_hidden", 3), ("miou_hidden", 3), ("acc_hidden", 3)]
            L += ["## Track B on the hidden surface only (scan points the input camera does not see)", "",
                  f"Hidden part of the scan surface: {gar.groupby('name')['hidden_frac'].mean().mean() * 100:.0f} % on average.", "",
                  table(gar, "variant", vs, gh, "front_only", labels=VARIANTS), ""]
    open(f"{a.out}/results_gt.md", "w").write("\n".join(L))
    print("\n".join(L))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not hv.empty:
        sets = [s for s in SETS if s in set(hv["set"])]
        fig, axs = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.6), squeeze=False)
        for ax, st in zip(axs[0], sets):
            v = hv[(hv["set"] == st) & (hv["pitch"] == 0)]
            for m in meths:
                g = v[v["method"] == m].groupby("yaw")["id_ada"].mean()
                ax.plot(g.index, g.values, marker="o", ms=3, label=NAMES.get(m, m))
            ax.set_title(f"Identity vs. ground-truth scan\n{SETS[st]}", fontsize=10)
            ax.set_xlabel("yaw (deg)"); ax.set_ylabel("AdaFace cosine to scan render"); ax.grid(alpha=0.3)
        axs[0][0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_gt_identity_vs_yaw.png", dpi=160); plt.close(fig)
    if not head.empty and "speckle" in head and "id_ada_unseen" in head:   # speckle vs identity trade-off
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        for m in meths:
            h = head[head["method"] == m].groupby("name")[["speckle", "id_ada_unseen"]].mean()
            xs, ys = boot(h["speckle"]), boot(h["id_ada_unseen"])
            ax.errorbar(xs[0], ys[0], xerr=[[xs[0] - xs[1]], [xs[2] - xs[0]]], yerr=[[ys[0] - ys[1]], [ys[2] - ys[0]]],
                        fmt="o", ms=5, capsize=2, label=NAMES.get(m, m))
        if "speckle_gt" in head and head["speckle_gt"].notna().any():
            ax.axvline(head.groupby("name")["speckle_gt"].mean().mean(), color="k", ls="--", lw=1)
            ax.text(head.groupby("name")["speckle_gt"].mean().mean(), ax.get_ylim()[0], " scan", fontsize=7, va="bottom")
        ax.set_xlabel("colour-speckle index (lower = cleaner)", fontsize=8)
        ax.set_ylabel("AdaFace cosine to scan, unseen views", fontsize=8); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_gt_tradeoff.png", dpi=170); plt.close(fig)
    for kind, n in (("head", 4), ("garments", 4), ("body", 3)):
        ps = sorted(glob.glob(f"{a.eval_dir}/strips/gt_scan_*_{kind}.jpg"))[:n]
        ps += sorted(glob.glob(f"{a.eval_dir}/strips/gt_mgn_*_{kind}.jpg"))[:max(0, n - len(ps))]
        ims = [cv2.imread(p) for p in ps]
        ims = [i for i in ims if i is not None]
        if ims:
            w = max(i.shape[1] for i in ims)
            ims = [cv2.copyMakeBorder(i, 0, 8, 0, w - i.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
            if kind == "head" and len(ims) > 1:
                hh = max(i.shape[0] for i in ims)
                ims = [cv2.copyMakeBorder(i, 0, hh - i.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
                cv2.imwrite(f"{a.out}/fig_gt_{kind}.jpg", np.hstack(ims))
            else:
                cv2.imwrite(f"{a.out}/fig_gt_{kind}.jpg", np.vstack(ims))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

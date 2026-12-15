"""Track B tables and figures from <root>[/<tag>]/<tag>_per_subject.csv and the panels/*.jpg next to it."""
import argparse, glob, os
import numpy as np, pandas as pd, cv2
os.environ["MPLBACKEND"] = "Agg"        # Jupyter's inline backend is not installed in this env
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG_LABEL = {"baseline": "LHM-MINI avatars (Stage 1)", "refined_full": "Track-A-refined avatars (Ours-base)"}
VARIANTS = [("front_only", "front view only"), ("no_smooth", "multi-view, no smoothing"),
            ("plain_smooth", "multi-view + plain graph smoothing"),
            ("color_smooth", "multi-view + colour-aware smoothing"),
            ("ours", "multi-view + colour-aware smoothing + stray removal (ours)")]
SCORERS = [("", "labelling parser (ATR SegFormer-B2)"), ("_indep", "independent parser (FASHN SegFormer-B4)")]
QUALITY = [("frac_upper", "upper garment share of Gaussians", 1), ("frac_lower", "lower garment share", 1),
           ("frac_never_seen", "Gaussians seen by no view", 1), ("strays_removed", "stray garment pieces removed", 0),
           ("stray_gaussians_pct", "Gaussians relabelled by stray removal (%)", 0), ("garment_unseen_pct", "garment Gaussians re-textured (%)", 0),
           ("pen_before_pct", "penetration before push (%)", 0), ("pen_after_pct", "penetration after push (%)", 0),
           ("pushed_pct", "garment Gaussians pushed (%)", 0), ("push_mean_mm", "mean push (mm)", 0),
           ("clearance_median_mm", "median garment-body clearance (mm)", 0),
           ("coverage_without_pct", "body coverage under garment, no completion (%)", 0),
           ("coverage_with_pct", "body coverage under garment, completed (%)", 0),
           ("recomp_psnr", "recomposition PSNR (dB)", 0), ("recomp_lpips", "recomposition LPIPS", 0),
           ("time_s", "time per person (s)", 0)]


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return (x.mean() if len(x) else np.nan, np.nan, np.nan, len(x))
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def fmt(m, lo, hi):
    if not np.isfinite(m):
        return ""
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else f"{m:.3f}"


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f"{a.root}/*_per_subject.csv") + glob.glob(f"{a.root}/*/*_per_subject.csv"))
    files.sort(key=lambda f: not os.path.basename(f).startswith("baseline_"))   # the LHM baseline input first
    dfs = {os.path.basename(f)[: -len("_per_subject.csv")]: pd.read_csv(f) for f in files}
    pdir = {os.path.basename(f)[: -len("_per_subject.csv")]: os.path.dirname(f) for f in files}
    md = ["# Track B results: garment layers on Gaussian avatars\n",
          "Mean over people with a bootstrap 95% CI in brackets. IoU = the 3D garment layer rendered at 6 held-out "
          "views (not used for voting) against a 2D parser's garment mask at those views: the labelling parser "
          "(ATR SegFormer-B2, which also produced the votes) and an independent parser (FASHN SegFormer-B4, trained "
          "on separate data, used only for scoring). *Parser agreement* = IoU between the two parsers' masks, a "
          "ceiling for what a 3D layer can score. Penetration = garment Gaussian centres more than 0.1 % of body "
          "height inside the body layer (PS1 target < 1 %).\n"]
    for tag, d in dfs.items():
        md.append(f"\n## Input: {TAG_LABEL.get(tag, tag)} (n = {len(d)})\n")
        scorers = [(sx, lab) for sx, lab in SCORERS if f"iou_upper_ours{sx}" in d]
        cols = ["label lifting"] + [f"{g} IoU, {lab.split(' (')[0]}" for g in ("upper", "lower") for _, lab in scorers]
        rows = []
        for k, lab in VARIANTS:
            r = {"label lifting": lab}
            for g in ("upper", "lower"):
                for sx, slab in scorers:
                    c = f"iou_{g}_{k}{sx}"
                    r[f"{g} IoU, {slab.split(' (')[0]}"] = fmt(*boot(d[c])[:3]) if c in d else ""
            rows.append(r)
        if "parser_agreement_upper" in d:
            r = {"label lifting": "*2D parser agreement (ceiling)*"}
            for g in ("upper", "lower"):
                r[f"{g} IoU, independent parser"] = fmt(*boot(d[f"parser_agreement_{g}"])[:3])
            rows.append(r)
        n_up, n_lo = int(d["iou_upper_ours"].notna().sum()), int(d["iou_lower_ours"].notna().sum())
        md += [f"### Garment layer vs 2D parsers at held-out views (people with the garment: upper {n_up}, lower {n_lo})\n",
               md_table(rows, cols)]
        rows = []
        for sx, slab in scorers:
            for g in ("upper", "lower"):
                for k, lab in VARIANTS[:-1]:
                    c0, c1 = f"iou_{g}_{k}{sx}", f"iou_{g}_ours{sx}"
                    if c0 in d and c1 in d:
                        diff = (d[c1] - d[c0]).values
                        m, lo, hi, n = boot(diff)
                        fin = diff[np.isfinite(diff)]
                        rows.append({"scored by": slab.split(" (")[0], "garment": g, "ours minus": lab,
                                     "delta IoU": fmt(m, lo, hi), "n": n,
                                     "people improved": f"{(fin > 1e-9).mean():.2f}" if len(fin) else "",
                                     "unchanged": f"{(np.abs(fin) <= 1e-9).mean():.2f}" if len(fin) else ""})
        md += ["\n### Paired IoU gain of ours over each ablation\n",
               md_table(rows, ["scored by", "garment", "ours minus", "delta IoU", "n", "people improved", "unchanged"])]
        rows = [{"metric": lab, "value": fmt(*boot(d[c])[:3])} for c, lab, _ in QUALITY if c in d]
        md += ["\n### Layer quality\n", md_table(rows, ["metric", "value"])]
        if "set" in d and d["set"].notna().any():
            cs = [c for c in ["iou_upper_ours", "iou_lower_ours", "iou_upper_ours_indep", "iou_lower_ours_indep",
                              "pen_after_pct", "coverage_with_pct", "recomp_psnr"] if c in d]
            per = d.groupby("set")[cs].mean().round(3)
            md += ["\n### By test set\n", md_table(per.reset_index().to_dict("records"), ["set"] + list(per.columns))]

    # ---- metric figure (first tag = main input)
    if dfs:
        tag, d = next(iter(dfs.items()))
        sx = "_indep" if "iou_upper_ours_indep" in d else ""
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
        w = 0.16
        cmap = ["#9e9e9e", "#f39c12", "#5dade2", "#2471a3", "#1e8449"]
        for i, (k, lab) in enumerate(VARIANTS):
            vals = [np.nanmean(d.get(f"iou_{g}_{k}{sx}", np.nan)) for g in ("upper", "lower")]
            axs[0].bar(np.arange(2) + (i - 2) * w, vals, w, label=lab, color=cmap[i])
        if f"parser_agreement_upper" in d and sx:
            for j, g in enumerate(("upper", "lower")):
                y = np.nanmean(d[f"parser_agreement_{g}"])
                axs[0].plot([j - 2.6 * w, j + 2.6 * w], [y, y], "k--", lw=1)
            axs[0].plot([], [], "k--", lw=1, label="agreement of the two 2D parsers")
        axs[0].set_xticks(range(2)); axs[0].set_xticklabels(["upper garment", "lower garment"]); axs[0].set_ylim(0, 1)
        axs[0].set_ylabel("IoU at held-out views" + ("\n(independent parser)" if sx else ""))
        axs[0].legend(fontsize=6.5, loc="lower right")
        axs[1].bar(["before push", "after push"], [d.pen_before_pct.mean(), d.pen_after_pct.mean()], color=["#c0392b", "#27ae60"])
        axs[1].axhline(1.0, color="k", ls="--", lw=1); axs[1].text(1.4, 1.0, "PS1 target 1 %", fontsize=7, va="bottom", ha="right")
        axs[1].set_ylabel("cloth-body penetration (%)")
        axs[2].bar(["garment removed", "completed body"], [d.coverage_without_pct.mean(), d.coverage_with_pct.mean()],
                   color=["#888", "#2471a3"])
        axs[2].set_ylabel("body coverage under garment (%)"); axs[2].set_ylim(0, 100)
        for ax in axs:
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_trackB_metrics.png", dpi=160); plt.close(fig)

        # ---- qualitative montage: first 4 Set A + first 2 Set B people
        names = list(d.image)
        if "set" in d and d["set"].notna().any():
            names = sorted(d[d.set == "A_deepfashion"].image)[:4] + sorted(d[d.set == "B_lhm_real"].image)[:2]
        names = names[:6] if names else []
        paths = [f"{pdir[tag]}/panels/{n}.jpg" for n in names]
        panels = [cv2.imread(p) for p in paths if os.path.exists(p)]
        if panels:
            Wp = panels[0].shape[1]; T = Wp // 5
            head = np.full((34, Wp, 3), 255, np.uint8)
            for i, t in enumerate(["original", "semantic labels", "body layer (completed)", "garment layers", "garment edited"]):
                cv2.putText(head, t, (i * T + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * T / 320, (0, 0, 0), 1, cv2.LINE_AA)
            sep = np.full((8, Wp, 3), 255, np.uint8)
            blocks = [head] + [x for p in panels for x in (p, sep)]
            cv2.imwrite(f"{a.out}/fig_trackB_layers.jpg", cv2.vconcat(blocks), [cv2.IMWRITE_JPEG_QUALITY, 88])
            md.append("\n`fig_trackB_layers.jpg`: per person, front (top) and back (bottom): original avatar, semantic "
                      "labels lifted to the Gaussians, body layer with the completed region under the garments, garment "
                      "layers alone, and an edit (garments recoloured) to show they are independent layers.\n")
    open(f"{a.out}/results_trackB.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

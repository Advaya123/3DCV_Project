"""Collect every evaluation run into the report's tables and figures.

Reads  <eval_root>/<tag>/<tag>_per_view.csv, _per_image.csv  and  <refined_root>/<cfg>/logs/*.json
Writes <out>/results.md (all tables), results_main.csv, results_delta.csv, results_per_yaw.csv,
       fig_identity_vs_yaw.png, fig_heldout.png, fig_training_curves.png, fig_qualitative.jpg
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

ORDER = ["baseline", "photo_only", "id_only", "id_eot", "full", "no_densify", "colors_only", "frontal_only",
         "robust_no_resaug", "robust_no_lowpass", "robust"]
LABEL = {"baseline": "LHM-MINI baseline", "photo_only": "+ photometric anchor only",
         "id_only": "+ identity loss (no EOT)", "id_eot": "+ identity loss + EOT", "full": "Ours-base",
         "no_densify": "Ours-base w/o head densification", "colors_only": "Ours-base, colours only (no offsets)",
         "frontal_only": "Ours-base, frontal view only",
         "robust_no_resaug": "Ours-base + graph low-pass", "robust_no_lowpass": "Ours-base + resolution EOT",
         "robust": "Ours-robust (base + low-pass + res. EOT)"}
BOLD = ("baseline", "full", "robust")
ROBUST_METRICS = ["ada_train", "ada_blur_train", "mbf_train", "ada_45", "ada_blur_45", "mbf_45",
                  "ada_heldout", "ada_blur_heldout", "mbf_heldout", "speckle"]
TRAIN = ["yaw+0", "yaw+15", "yaw-15", "yaw+30", "yaw-30"]
HELD = ["yaw+45", "yaw-45"]
YAW_VIEWS = ["yaw-45", "yaw-30", "yaw-15", "yaw+0", "yaw+15", "yaw+30", "yaw+45"]


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                     else ("" if isinstance(v, float) else str(v)) for v in r.values) + " |")
    return "\n".join(out)


def per_subject(pv, pi):
    rows = []
    for name, d in pv.groupby("image"):
        m = lambda views, col="adaface": float(d[d.view.isin(views)][col].mean()) if col in d else np.nan
        sweep = d[d.view.str.startswith("yaw")]
        rows.append(dict(image=name, set=d.set.iloc[0],
                         ada_train=m(TRAIN), ada_45=m(HELD), ada_matched=m(["matched"]), ada_heldout=m(["heldout"]),
                         arc_train=m(TRAIN, "arcface"), arc_45=m(HELD, "arcface"),
                         arc_matched=m(["matched"], "arcface"), arc_heldout=m(["heldout"], "arcface"),
                         ada_blur_train=m(TRAIN, "ada_blur"), ada_blur_45=m(HELD, "ada_blur"),
                         ada_blur_heldout=m(["heldout"], "ada_blur"),
                         mbf_train=m(TRAIN, "mbf"), mbf_45=m(HELD, "mbf"), mbf_heldout=m(["heldout"], "mbf"),
                         speckle=float(d["speckle"].mean()) if "speckle" in d else np.nan,
                         det_rate=float(sweep.detected.astype(str).str.lower().eq("true").mean()),
                         nme_matched=m(["matched"], "nme"), nme_heldout=m(["heldout"], "nme"),
                         lpips_matched=m(["matched"], "lpips")))
    df = pd.DataFrame(rows)
    keep = [c for c in ["image", "view_consistency", "n_gaussians", "fps", "real_real_adaface", "real_real_arcface",
                        "real_real_ada_blur", "real_real_mbf", "photo_speckle"] if c in pi]
    return df.merge(pi[keep], on="image", how="left")


def bootstrap(diff, n=10000, seed=0):
    diff = np.asarray(diff, float); diff = diff[np.isfinite(diff)]
    if len(diff) < 3:
        return np.nan, np.nan, np.nan, len(diff)
    rng = np.random.default_rng(seed)
    bs = rng.choice(diff, (n, len(diff))).mean(1)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(diff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", required=True); ap.add_argument("--refined_root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pv, subj = {}, {}
    for t in ORDER:
        f = f"{a.eval_root}/{t}/{t}_per_view.csv"
        if os.path.exists(f):
            pv[t] = pd.read_csv(f)
            subj[t] = per_subject(pv[t], pd.read_csv(f"{a.eval_root}/{t}/{t}_per_image.csv"))
    tags = [t for t in ORDER if t in subj]
    md = ["# Stage 2 results (PS1 Track A)\n",
          "Identity = cosine similarity between the photo and the render, AdaFace IR-101 (WebFace12M) unless "
          "marked ArcFace (insightface w600k_r50). Neither network is used in training (Stage 2 trains with "
          "CVLFace ArcFace IR-101 WebFace4M). *train yaws* = 0, +-15, +-30 (seen in training); *+-45* = never "
          "seen in training; *matched* = camera at the input photo's head pose; *held-out real* = camera at the "
          "head pose of a second real photo of the same person, compared against that photo (Set A only).\n"]

    # ---- main table, per subset
    main_rows = []
    for subset, sel in [("all", lambda d: d), ("A_deepfashion", lambda d: d[d.set == "A_deepfashion"]),
                        ("B_lhm_real", lambda d: d[d.set == "B_lhm_real"])]:
        for t in tags:
            d = sel(subj[t])
            if not len(d):
                continue
            main_rows.append(dict(subset=subset, method=LABEL[t], n=len(d),
                                  ada_train=d.ada_train.mean(), ada_45=d.ada_45.mean(), ada_matched=d.ada_matched.mean(),
                                  ada_heldout=d.ada_heldout.mean(), arc_train=d.arc_train.mean(), arc_45=d.arc_45.mean(),
                                  arc_heldout=d.arc_heldout.mean(), det_rate=d.det_rate.mean(),
                                  nme_matched=d.nme_matched.mean(), lpips_matched=d.lpips_matched.mean(),
                                  view_consistency=d.view_consistency.mean() if "view_consistency" in d else np.nan,
                                  n_gaussians=d.n_gaussians.mean() if "n_gaussians" in d else np.nan,
                                  fps=d.fps.mean() if "fps" in d else np.nan))
    main = pd.DataFrame(main_rows); main.to_csv(f"{a.out}/results_main.csv", index=False)
    for subset in main.subset.unique():
        md += [f"\n## Main results, subset: {subset}\n", md_table(main[main.subset == subset].drop(columns="subset"))]
    rr = None
    if "baseline" in subj and "real_real_adaface" in subj["baseline"]:
        rr = subj["baseline"][subj["baseline"].set == "A_deepfashion"]
        md.append(f"\nReference (Set A): identity between the two *real* photos of each person: AdaFace "
                  f"{rr.real_real_adaface.mean():.3f}, ArcFace {rr.real_real_arcface.mean():.3f}.\n")

    # ---- robustness table: is the gain identity, or texture only face networks respond to?
    if any(subj[t]["ada_blur_train"].notna().any() for t in tags):
        rob = pd.DataFrame([dict(method=LABEL[t], **{k: subj[t][k].mean() for k in ROBUST_METRICS}) for t in tags])
        rob.to_csv(f"{a.out}/results_robustness.csv", index=False)
        md += ["\n## Robustness checks (all subjects; held-out columns = Set A)\n",
               "*ada* = AdaFace on the rendered crop; *ada_blur* = AdaFace after a sigma-2 px Gaussian blur of both "
               "render and photo (stronger than any blur seen in training); *mbf* = insightface MobileFaceNet, an "
               "architecture unrelated to the training network; *speckle* = fine-scale chroma / luminance energy of "
               "the face (lower = cleaner, no network involved). A real identity gain should survive the blur and "
               "the change of network.\n", md_table(rob)]
        refs = []
        if rr is not None:
            for k, lab in [("real_real_ada_blur", "AdaFace-blur"), ("real_real_mbf", "MobileFaceNet")]:
                if k in rr and rr[k].notna().any():
                    refs.append(f"{lab} {rr[k].mean():.3f}")
        if "photo_speckle" in subj[tags[0]]:
            refs.append(f"speckle index of the real input photos {subj[tags[0]].photo_speckle.mean():.3f}")
        if refs:
            md.append("\nReferences: real-photo vs real-photo (Set A) " + ", ".join(refs) + ".\n")

    # ---- paired differences with bootstrap 95% CIs: vs baseline, and the robust variants vs Ours-base
    lower_better = lambda mt: mt.startswith("lpips") or mt == "speckle"

    def paired(ref_tag, targets, metrics):
        out = []
        b = subj[ref_tag].set_index("image")
        for t in targets:
            d = subj[t].set_index("image").reindex(b.index)
            for metric in metrics:
                if metric not in d or not d[metric].notna().any():
                    continue
                diff = (d[metric] - b[metric]).values
                mean, lo, hi, n = bootstrap(diff)
                fin = diff[np.isfinite(diff)]
                better = float(np.mean((fin < 0) if lower_better(metric) else (fin > 0))) if len(fin) else np.nan
                out.append(dict(method=LABEL[t], metric=metric, delta=mean, ci_low=lo, ci_high=hi, n=n,
                                frac_subjects_improved=better))
        return pd.DataFrame(out)

    BASE_METRICS = ["ada_train", "ada_45", "ada_matched", "ada_heldout", "arc_45", "arc_heldout", "lpips_matched",
                    "ada_blur_train", "ada_blur_45", "ada_blur_heldout", "mbf_45", "mbf_heldout", "speckle"]
    delta = paired("baseline", [t for t in tags if t != "baseline"], BASE_METRICS) if "baseline" in subj else pd.DataFrame()
    delta.to_csv(f"{a.out}/results_delta.csv", index=False)
    if len(delta):
        md += ["\n## Change vs baseline (paired over subjects, mean and bootstrap 95% CI)\n",
               "A CI that does not contain 0 is a reliable change. For LPIPS and speckle lower is better.\n",
               md_table(delta)]
    rv = [t for t in ("robust_no_resaug", "robust_no_lowpass", "robust") if t in subj]
    if "full" in subj and rv:
        dr = paired("full", rv, BASE_METRICS)
        dr.to_csv(f"{a.out}/results_delta_vs_base.csv", index=False)
        if len(dr):
            md += ["\n## Robust variants: change vs Ours-base (paired, bootstrap 95% CI)\n", md_table(dr)]

    # ---- identity vs yaw curve
    yrows = []
    for t in tags:
        for v in YAW_VIEWS:
            x = pv[t][pv[t].view == v]
            yrows.append(dict(method=LABEL[t], view=v, adaface=x.adaface.mean(), arcface=x.arcface.mean(),
                              det_rate=x.detected.astype(str).str.lower().eq("true").mean()))
    yaw = pd.DataFrame(yrows); yaw.to_csv(f"{a.out}/results_per_yaw.csv", index=False)
    md += ["\n## AdaFace identity per yaw (all subjects)\n",
           md_table(yaw.pivot(index="method", columns="view", values="adaface")[YAW_VIEWS]
                    .reindex([LABEL[t] for t in tags]).reset_index())]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    xs = [int(v[3:]) for v in YAW_VIEWS]
    for t in tags:
        y = [yaw[(yaw.method == LABEL[t]) & (yaw.view == v)].adaface.values[0] for v in YAW_VIEWS]
        ax.plot(xs, y, marker="o", lw=2.5 if t in BOLD else 1.2, label=LABEL[t], ls="-" if t in BOLD else "--")
    ax.axvspan(-30, 30, color="0.92", zorder=0)
    ax.text(0, 0.98, "yaws used in training", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.text(45, 0.02, "held out", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("camera yaw (deg)"); ax.set_ylabel("AdaFace identity (cosine)"); ax.set_xticks(xs)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1)); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(f"{a.out}/fig_identity_vs_yaw.png", dpi=160); plt.close(fig)

    # ---- held-out real view bar chart
    if "ada_heldout" in main:
        mA = main[main.subset == "A_deepfashion"]
        if len(mA):
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            col = {LABEL["full"]: "#c0392b", LABEL["robust"]: "#2471a3"}
            ax.barh(mA.method, mA.ada_heldout, color=[col.get(m, "#888") for m in mA.method])
            ax.set_xlabel("AdaFace identity vs. held-out real photo (Set A)"); ax.invert_yaxis(); fig.tight_layout()
            fig.savefig(f"{a.out}/fig_heldout.png", dpi=160); plt.close(fig)

    # ---- training curves + runtime from the refinement logs
    trows = []
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for t in tags:
        logs = [json.load(open(f)) for f in glob.glob(f"{a.refined_root}/{t}/logs/*.json")]
        if not logs:
            continue
        trows.append(dict(method=LABEL[t], subjects=len(logs), sec_per_subject=np.mean([l["time_s"] for l in logs]),
                          gaussians=np.mean([l["n_gaussians"] for l in logs]), head_gaussians=np.mean([l["n_head"] for l in logs]),
                          mean_abs_dcolour=np.mean([l["mean_abs_dc"] for l in logs]),
                          mean_offset_mm=np.mean([l["mean_dmu_mm"] for l in logs])))
        its = [h["it"] for h in logs[0]["history"]]
        ids = np.mean([[h["id"] for h in l["history"]] for l in logs if len(l["history"]) == len(its)], 0)
        if np.any(ids > 0):
            ax.plot(its, ids, label=LABEL[t])
    ax.set_xlabel("iteration"); ax.set_ylabel("identity loss (training net, with EOT)"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{a.out}/fig_training_curves.png", dpi=160); plt.close(fig)
    if trows:
        md += ["\n## Stage 2 cost and size of the edits\n", md_table(pd.DataFrame(trows))]

    # ---- robustness figure: identity under blur / another network, and the speckle index
    if "baseline" in subj and any(subj[t]["ada_blur_train"].notna().any() for t in tags):
        show = [t for t in ("baseline", "photo_only", "full", "robust_no_resaug", "robust_no_lowpass", "robust") if t in subj]
        groups = [("ada_train", "AdaFace\ntrain yaws"), ("ada_blur_train", "AdaFace, blurred\ntrain yaws"),
                  ("mbf_train", "MobileFaceNet\ntrain yaws"), ("ada_45", "AdaFace\n±45° (unseen)"),
                  ("ada_heldout", "AdaFace\nheld-out real"), ("ada_blur_heldout", "AdaFace, blurred\nheld-out real")]
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[3.2, 1]))
        w = 0.8 / len(show)
        for i, t in enumerate(show):
            ax.bar(np.arange(len(groups)) + (i - (len(show) - 1) / 2) * w,
                   [subj[t][k].mean() for k, _ in groups], w, label=LABEL[t])
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for _, g in groups], fontsize=7)
        ax.set_ylabel("identity (cosine)"); ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 1.12)
        ax.legend(fontsize=6.5, ncol=3, loc="upper center")
        sp = [subj[t]["speckle"].mean() for t in show]
        ax2.barh([LABEL[t] for t in show], sp, color="#888"); ax2.invert_yaxis(); ax2.tick_params(labelsize=6.5)
        if "photo_speckle" in subj[show[0]]:
            ax2.axvline(subj[show[0]].photo_speckle.mean(), color="k", ls="--", lw=1)
            ax2.text(subj[show[0]].photo_speckle.mean(), 0.01, " real photos", fontsize=7, va="bottom",
                     transform=ax2.get_xaxis_transform())
        ax2.set_xlabel("colour-speckle index (lower = cleaner)", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_robustness.png", dpi=160); plt.close(fig)

    # ---- qualitative figure: baseline / Ours-base / Ours-robust strips, fixed subjects (first 4 of A, first 2 of B)
    rows_q = [t for t in ("baseline", "full", "robust") if t in subj]
    if "baseline" in subj and len(rows_q) > 1:
        ref = subj[rows_q[-1]]
        names = (sorted(ref[ref.set == "A_deepfashion"].image)[:4] + sorted(ref[ref.set == "B_lhm_real"].image)[:2])
        tag_txt = {"baseline": "LHM", "full": "base", "robust": "robust"}
        blocks = []
        for n in names:
            strips = [cv2.imread(f"{a.eval_root}/{t}/views/{n}_strip.png") for t in rows_q]
            if any(s is None for s in strips):
                continue
            lab = []
            for t, s in zip(rows_q, strips):
                m = np.full((s.shape[0], 64, 3), 255, np.uint8)
                cv2.putText(m, tag_txt[t], (4, s.shape[0] // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                lab.append(cv2.hconcat([m, s]))
            blocks.append(cv2.vconcat(lab + [np.full((12, lab[0].shape[1], 3), 255, np.uint8)]))
        if blocks:
            Wm = max(b.shape[1] for b in blocks)
            blocks = [cv2.copyMakeBorder(b, 0, 0, 0, Wm - b.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for b in blocks]
            cv2.imwrite(f"{a.out}/fig_qualitative.jpg", cv2.vconcat(blocks), [cv2.IMWRITE_JPEG_QUALITY, 90])
            md.append("\n`fig_qualitative.jpg`: for each person, one row per method (" + ", ".join(
                      f"{tag_txt[t]} = {LABEL[t]}" for t in rows_q) + "). Tiles: input photo crop, renders at yaw 0, "
                      "+15, -15, +30, -30, +45, -45, pose-matched render, then (Set A) the held-out real photo and the "
                      "render at its pose.\n")
    open(f"{a.out}/results.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

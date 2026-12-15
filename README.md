# PS1: Monocular 3D Human Uplifting: Face Identity and Garment Layers on LHM Gaussian Avatars

3D Computer Vision course project (Semester 5), Problem Statement 1.

**Team:** Advaya Bhardwaj (BT2024231) and Sindhoor Ganapathi Hegde (BT2024014).
Advaya: Stage 1 baseline and Track A (identity refinement, graph-TV prior). Sindhoor: Track B (garment layers) and the 3D ground-truth benchmark. Both of us worked on the evaluation design and the report (Sec. 7 of the report).

- **Stage 1 (baseline):** LHM-MINI turns one photo into a 3D Gaussian avatar.
- **Track A (face detail and identity):** multi-view identity refinement of the avatar's head Gaussians, with an edge-preserving graph total-variation colour prior against colour speckle.
- **Track B (garments):** splits the avatar into garment layers and a completed body layer, with no cloth–body penetration and inpainted hidden texture.
- **Evaluation with 3D ground truth (PS1 Sec. 1.5):** all 96 real scans of clothed people (MGN digital wardrobe) with per-point garment labels; Chamfer / P2S / normal error (ICON/ECON), NoW-style head metrics, identity against the scan's renders, and per-garment IoU.

The 5-page report is [`report/report.pdf`](report/report.pdf); its LaTeX source (pdfLaTeX, e.g. Overleaf) is in [`report/latex/`](report/latex/).

## Results (28 people; paired against the LHM-MINI baseline; 95% bootstrap CIs in `results/`)

| | LHM-MINI | Ours |
|---|---|---|
| Face identity vs. a **held-out real photo** (AdaFace, not used in training) | 0.132 | **0.699** |
| Face identity at ±45° yaw (never trained on) | 0.136 | **0.652** |
| same under strong blur / with MobileFaceNet (held-out photo) | 0.181 / 0.196 | **0.595 / 0.628** |
| 2D landmark error, NME (lower is better) | 0.040 | **0.031** |
| Separate garment layers | none | upper + lower |
| Cloth–body penetration (target < 1%) | n/a | **0.017%** |
| Body coverage under the garment | 11.5% | **93.9%** |
| Garment IoU at held-out views: labelling parser / independent parser | n/a | **0.846 / 0.792** (2D parsers agree with each other at 0.768) |

### With 3D ground truth (all 96 MGN scans; `results/gt3d/results_gt.md`)

| | LHM-MINI | Ours |
|---|---|---|
| Body Chamfer / P2S to the scan, after posing with LHM's own SMPL-X estimate | 1.87 / 2.11 cm | 1.72 / 1.85 cm (Track A changes only the head; the drop comes from the densified head's extra low-error points) |
| Face identity vs. the scan's renders at viewpoints never trained on (AdaFace / ArcFace) | 0.297 / 0.311 | **0.492 / 0.493** with the TV prior (better for 96/96 people) |
| Colour-speckle index of the face (scans: 0.200) | 0.267 | 0.371 without the TV prior → **0.302** with it (−0.069 [−0.071, −0.067], identity −0.004) |
| Head P2S (NoW-style) / head PSNR vs. scan | 13.0 mm / 14.6 dB | 12.4 mm / 13.5 dB |
| Garment IoU vs. the scan's own labels (upper / lower): front view only → ours | 0.884 / 0.856 | **0.894 / 0.879** (+0.011 / +0.024, CIs exclude 0) |
| The same on the scan surface the input camera does not see | 0.874 / 0.836 | **0.890 / 0.873** (+0.016 / +0.037) |

Compute: everything runs on one Kaggle Tesla T4 (16 GB).

| Stage | Time | Peak GPU memory |
|---|---|---|
| LHM-MINI inference | ~17 s per person | 14.1 GiB (14 475 MiB, nvidia-smi) |
| Track A refinement | ~15 s per person (the TV prior adds ~3 s) | 0.7 GiB |
| Track B | ~20 s per person | 3.3 GiB |

The final runs total about 8 T4 GPU-hours (sum of the logged run times; the 3D-GT notebook on 96 scans is about 6 of them, including 2.3 GPU-hours of scoring).

## Repository layout

```
notebooks/
  PS1_Stage1_LHM_baseline_kaggle.ipynb      Stage 1: LHM-MINI install + inference, peak VRAM / time
  PS1_Stage2b_robust_identity_kaggle.ipynb  Stage 1 + Track A end to end (test set, LHM, 10 configs, scoring, tables)
  PS1_TrackB_garment_layers_kaggle.ipynb    Track B (input: LHM / Track-A PLYs from the notebook above)
  PS1_GT3D_v3_kaggle.ipynb                  3D-ground-truth benchmark: 96 MGN scans -> LHM, Track A (base, TV w=1, w=4), Track B -> 3D scoring
src/
  common.py          Gaussian PLY I/O, cameras, gsplat rendering, face alignment, face models, kNN graph
  remote_zip.py      reads single files from a remote zip with HTTP range requests
  fetch_testset.py   builds the 28-person test set (DeepFashion-MultiModal + LHM examples)
  refine_head.py     Track A method, ablations and the graph-TV colour prior (configs tv, tv_strong)
  eval_identity.py   Track A scoring (AdaFace, ArcFace, MobileFaceNet, blur, NME, LPIPS, speckle)
  summarize.py       Track A tables (paired bootstrap CIs) and figures
  trackb.py          Track B method, ablations and metrics
  summarize_b.py     Track B tables and figures
  gt_common.py       scan loading (OBJ/GLB), surfel rendering of scans, ICP (two-way, bounded scale), SMPL-X LBS
  gt_fetch.py        MGN download/normalisation, garment labels from the registration's UV segmentation, input renders
  pose_dump.py       saves LHM's own Multi-HMR body estimate (pose, camera, vertices) for each photo
  gt_eval.py         poses the canonical avatars, aligns to the scan, body / head / garment metrics
  summarize_gt.py    3D-GT tables (paired bootstrap CIs) and figures
results/
  stage1/            LHM time, peak VRAM, test-set list
  trackA/            results.md (all tables), figures, per-view / per-image CSVs for every config
  trackB/            results_trackB.md, figures, per-person CSVs (LHM input and Track-A input)
  gt3d/              results_gt.md, per-person / per-view CSVs, per-person alignment, figures, scoring logs
report/              report.pdf (5-page report) and latex/ (its LaTeX source and figures)
```

## Reproducing

All compute runs on Kaggle (free GPU, *Accelerator: GPU T4 x2*, *Internet: On*). The notebooks are self-contained: they install a Python 3.10 environment (torch 2.3.0 + CUDA 12.1, prebuilt gsplat / pytorch3d wheels) and write the `src/` scripts with `%%writefile`.

1. **Stage 1 + Track A.** Run `PS1_Stage2b_robust_identity_kaggle.ipynb` (about 2 h). It fetches the test set, runs LHM-MINI, refines and scores every configuration, and writes `stage2b_results.zip` (tables and figures) and `stage2b_gaussians.zip` (PLYs).
2. **Track B.** Make a Kaggle dataset `trackB_inputs.zip` containing `baseline_ply/` and `refined_full/` from `stage2b_gaussians.zip`, plus `baseline_cameras.json` (from `eval/baseline/`) and `testset.csv`. Attach it and run `PS1_TrackB_garment_layers_kaggle.ipynb` (about 30 min).

3. **3D ground truth.** Run `PS1_GT3D_v3_kaggle.ipynb` (no inputs; GPU T4 x2, Internet on; about 4 h, best as *Save & Run All*). It downloads the MGN digital wardrobe, renders one input photo per scan, runs LHM-MINI, Track A (base and two TV weights) and Track B on all 96 scans, scores them against the scans, and writes `gt3d_results_v3.zip`.

Seeds are fixed. A second full Track A run reproduced the main number (0.849 vs. 0.850).

**Which notebook produces which table of the report:**

| Report | Notebook | Output file |
|---|---|---|
| Table 1 (time per person, peak VRAM) | every notebook prints its own; Stage 1 in `PS1_Stage1_LHM_baseline_kaggle.ipynb` | `results/stage1/` |
| Table 2 (Track A ablations, 28 people) | `PS1_Stage2b_robust_identity_kaggle.ipynb` | `results/trackA/results.md` |
| Table 3 (Track A vs. 3D ground truth) and the scan columns of Table 4 | `PS1_GT3D_v3_kaggle.ipynb` | `results/gt3d/results_gt.md` |
| Table 4, 28-person columns, and the layer-quality numbers | `PS1_TrackB_garment_layers_kaggle.ipynb` | `results/trackB/results_trackB.md` |

## Data, models and licences

- **Test images:**
  - DeepFashion-MultiModal test split (Jiang et al., Text2Human, SIGGRAPH 2022), via the HuggingFace Parts2Whole release. Used for research evaluation only. The dataset is not redistributed here; figures show renders and small crops of the inputs.
  - LHM's example images.
- **3D ground truth:** MGN digital wardrobe (Bhatnagar et al., ICCV 2019; MPI, research licence; faces blurred by the dataset). Downloaded by the notebook, not redistributed here.
- **Models, all pretrained and none trained by us:**
  - LHM-MINI (aigc3d/LHM), including its Multi-HMR body estimator and SMPL-X.
  - CVLFace ArcFace IR-101 (WebFace4M): training signal.
  - CVLFace AdaFace IR-101 (WebFace12M) and insightface buffalo_l / buffalo_s: scoring only.
  - SegFormer-B2 clothes parser (`mattmdjaga/segformer_b2_clothes`, ATR): labelling.
  - FASHN Human Parser (SegFormer-B4, NVIDIA SegFormer licence, non-commercial): scoring only.
  - LPIPS (AlexNet).

## Limitations

- **3D ground truth is MGN only.** NoW (face-only), CAPE (untextured) and 4D-Dress all need registration; MGN faces are blurred, so real-face identity is measured against held-out photos.
- **Track A adds colour speckle** to the face; the TV prior removes about two thirds of the added speckle at a negligible identity cost (−0.004; tested on the scans), but the face stays above the scans' speckle level and 1.2 dB below the baseline's head PSNR.
- **Track B's body under loose clothes** follows the garment shape, because no SMPL-X fit is used.

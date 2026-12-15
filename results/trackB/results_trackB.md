# Track B results: garment layers on Gaussian avatars

Mean over people with a bootstrap 95% CI in brackets. IoU = the 3D garment layer rendered at 6 held-out views (not used for voting) against a 2D parser's garment mask at those views: the labelling parser (ATR SegFormer-B2, which also produced the votes) and an independent parser (FASHN SegFormer-B4, trained on separate data, used only for scoring). *Parser agreement* = IoU between the two parsers' masks, a ceiling for what a 3D layer can score. Penetration = garment Gaussian centres more than 0.1 % of body height inside the body layer (PS1 target < 1 %).


## Input: LHM-MINI avatars (Stage 1) (n = 28)

### Garment layer vs 2D parsers at held-out views (people with the garment: upper 28, lower 26)

| label lifting | upper IoU, labelling parser | upper IoU, independent parser | lower IoU, labelling parser | lower IoU, independent parser |
|---|---|---|---|---|
| front view only | 0.780 [0.724, 0.832] | 0.772 [0.709, 0.828] | 0.693 [0.586, 0.789] | 0.558 [0.436, 0.675] |
| multi-view, no smoothing | 0.850 [0.805, 0.891] | 0.795 [0.728, 0.857] | 0.757 [0.663, 0.838] | 0.577 [0.454, 0.691] |
| multi-view + plain graph smoothing | 0.845 [0.798, 0.887] | 0.791 [0.724, 0.853] | 0.750 [0.657, 0.832] | 0.573 [0.451, 0.688] |
| multi-view + colour-aware smoothing | 0.847 [0.801, 0.890] | 0.793 [0.726, 0.855] | 0.754 [0.661, 0.835] | 0.575 [0.452, 0.690] |
| multi-view + colour-aware smoothing + stray removal (ours) | 0.846 [0.799, 0.889] | 0.792 [0.725, 0.855] | 0.753 [0.660, 0.834] | 0.574 [0.452, 0.689] |
| *2D parser agreement (ceiling)* |  | 0.768 [0.700, 0.831] |  | 0.538 [0.416, 0.654] |

### Paired IoU gain of ours over each ablation

| scored by | garment | ours minus | delta IoU | n | people improved | unchanged |
|---|---|---|---|---|---|---|
| labelling parser | upper | front view only | 0.067 [0.042, 0.097] | 28 | 0.96 | 0.00 |
| labelling parser | upper | multi-view, no smoothing | -0.004 [-0.008, -0.001] | 28 | 0.25 | 0.00 |
| labelling parser | upper | multi-view + plain graph smoothing | 0.002 [-0.001, 0.004] | 28 | 0.75 | 0.00 |
| labelling parser | upper | multi-view + colour-aware smoothing | -0.001 [-0.003, -0.000] | 28 | 0.36 | 0.32 |
| labelling parser | lower | front view only | 0.060 [0.030, 0.102] | 26 | 0.88 | 0.04 |
| labelling parser | lower | multi-view, no smoothing | -0.004 [-0.007, -0.001] | 26 | 0.23 | 0.04 |
| labelling parser | lower | multi-view + plain graph smoothing | 0.003 [0.001, 0.005] | 26 | 0.81 | 0.04 |
| labelling parser | lower | multi-view + colour-aware smoothing | -0.001 [-0.002, 0.000] | 26 | 0.27 | 0.35 |
| independent parser | upper | front view only | 0.021 [-0.001, 0.043] | 28 | 0.79 | 0.00 |
| independent parser | upper | multi-view, no smoothing | -0.002 [-0.004, -0.001] | 28 | 0.39 | 0.00 |
| independent parser | upper | multi-view + plain graph smoothing | 0.001 [-0.000, 0.003] | 28 | 0.68 | 0.00 |
| independent parser | upper | multi-view + colour-aware smoothing | -0.001 [-0.002, 0.000] | 28 | 0.29 | 0.32 |
| independent parser | lower | front view only | 0.017 [-0.003, 0.038] | 27 | 0.59 | 0.15 |
| independent parser | lower | multi-view, no smoothing | -0.002 [-0.005, -0.000] | 27 | 0.22 | 0.15 |
| independent parser | lower | multi-view + plain graph smoothing | 0.001 [0.000, 0.002] | 27 | 0.63 | 0.15 |
| independent parser | lower | multi-view + colour-aware smoothing | -0.000 [-0.002, 0.000] | 27 | 0.37 | 0.44 |

### Layer quality

| metric | value |
|---|---|
| upper garment share of Gaussians | 0.327 [0.292, 0.363] |
| lower garment share | 0.236 [0.190, 0.279] |
| Gaussians seen by no view | 0.156 [0.143, 0.168] |
| stray garment pieces removed | 4.000 [2.464, 5.643] |
| Gaussians relabelled by stray removal (%) | 0.240 [0.113, 0.391] |
| garment Gaussians re-textured (%) | 17.022 [15.214, 18.890] |
| penetration before push (%) | 10.196 [9.630, 10.775] |
| penetration after push (%) | 0.017 [0.012, 0.023] |
| garment Gaussians pushed (%) | 23.894 [22.782, 25.023] |
| mean push (mm) | 6.185 [6.067, 6.311] |
| median garment-body clearance (mm) | 10.539 [10.098, 10.982] |
| body coverage under garment, no completion (%) | 11.479 [8.889, 14.267] |
| body coverage under garment, completed (%) | 93.913 [93.682, 94.140] |
| recomposition PSNR (dB) | 33.464 [32.357, 34.634] |
| recomposition LPIPS | 0.023 [0.020, 0.026] |
| time per person (s) | 20.450 [19.714, 21.207] |

### By test set

| set | iou_upper_ours | iou_lower_ours | iou_upper_ours_indep | iou_lower_ours_indep | pen_after_pct | coverage_with_pct | recomp_psnr |
|---|---|---|---|---|---|---|---|
| A_deepfashion | 0.847 | 0.738 | 0.783 | 0.503 | 0.017 | 93.817 | 33.772 |
| B_lhm_real | 0.843 | 0.788 | 0.815 | 0.744 | 0.018 | 94.153 | 32.696 |

## Input: Track-A-refined avatars (Ours-base) (n = 28)

### Garment layer vs 2D parsers at held-out views (people with the garment: upper 28, lower 26)

| label lifting | upper IoU, labelling parser | upper IoU, independent parser | lower IoU, labelling parser | lower IoU, independent parser |
|---|---|---|---|---|
| front view only | 0.770 [0.715, 0.822] | 0.753 [0.692, 0.812] | 0.684 [0.574, 0.783] | 0.523 [0.398, 0.645] |
| multi-view, no smoothing | 0.841 [0.797, 0.882] | 0.783 [0.718, 0.845] | 0.740 [0.642, 0.826] | 0.539 [0.413, 0.659] |
| multi-view + plain graph smoothing | 0.836 [0.790, 0.877] | 0.780 [0.715, 0.842] | 0.735 [0.637, 0.821] | 0.536 [0.411, 0.656] |
| multi-view + colour-aware smoothing | 0.838 [0.793, 0.880] | 0.781 [0.716, 0.843] | 0.738 [0.641, 0.824] | 0.537 [0.412, 0.658] |
| multi-view + colour-aware smoothing + stray removal (ours) | 0.838 [0.793, 0.880] | 0.782 [0.716, 0.844] | 0.739 [0.641, 0.824] | 0.538 [0.413, 0.658] |
| *2D parser agreement (ceiling)* |  | 0.758 [0.698, 0.817] |  | 0.503 [0.381, 0.623] |

### Paired IoU gain of ours over each ablation

| scored by | garment | ours minus | delta IoU | n | people improved | unchanged |
|---|---|---|---|---|---|---|
| labelling parser | upper | front view only | 0.068 [0.041, 0.101] | 28 | 1.00 | 0.00 |
| labelling parser | upper | multi-view, no smoothing | -0.003 [-0.006, -0.001] | 28 | 0.11 | 0.00 |
| labelling parser | upper | multi-view + plain graph smoothing | 0.002 [0.001, 0.003] | 28 | 0.86 | 0.00 |
| labelling parser | upper | multi-view + colour-aware smoothing | 0.000 [-0.001, 0.001] | 28 | 0.29 | 0.32 |
| labelling parser | lower | front view only | 0.054 [0.026, 0.090] | 26 | 0.81 | 0.04 |
| labelling parser | lower | multi-view, no smoothing | -0.002 [-0.005, 0.001] | 26 | 0.23 | 0.04 |
| labelling parser | lower | multi-view + plain graph smoothing | 0.004 [0.001, 0.008] | 26 | 0.77 | 0.04 |
| labelling parser | lower | multi-view + colour-aware smoothing | 0.000 [-0.001, 0.001] | 26 | 0.31 | 0.46 |
| independent parser | upper | front view only | 0.028 [0.005, 0.055] | 28 | 0.82 | 0.00 |
| independent parser | upper | multi-view, no smoothing | -0.002 [-0.003, -0.001] | 28 | 0.36 | 0.00 |
| independent parser | upper | multi-view + plain graph smoothing | 0.002 [-0.000, 0.003] | 28 | 0.75 | 0.00 |
| independent parser | upper | multi-view + colour-aware smoothing | 0.000 [-0.001, 0.002] | 28 | 0.29 | 0.32 |
| independent parser | lower | front view only | 0.015 [-0.003, 0.034] | 28 | 0.54 | 0.18 |
| independent parser | lower | multi-view, no smoothing | -0.001 [-0.002, 0.000] | 28 | 0.29 | 0.18 |
| independent parser | lower | multi-view + plain graph smoothing | 0.002 [0.000, 0.004] | 28 | 0.68 | 0.18 |
| independent parser | lower | multi-view + colour-aware smoothing | 0.001 [-0.000, 0.002] | 28 | 0.36 | 0.57 |

### Layer quality

| metric | value |
|---|---|
| upper garment share of Gaussians | 0.206 [0.184, 0.229] |
| lower garment share | 0.136 [0.109, 0.161] |
| Gaussians seen by no view | 0.222 [0.204, 0.240] |
| stray garment pieces removed | 3.321 [2.143, 4.607] |
| Gaussians relabelled by stray removal (%) | 0.107 [0.052, 0.171] |
| garment Gaussians re-textured (%) | 17.254 [15.363, 19.189] |
| penetration before push (%) | 10.920 [10.232, 11.622] |
| penetration after push (%) | 0.049 [0.033, 0.068] |
| garment Gaussians pushed (%) | 26.148 [24.541, 27.816] |
| mean push (mm) | 6.271 [6.150, 6.400] |
| median garment-body clearance (mm) | 10.024 [9.480, 10.542] |
| body coverage under garment, no completion (%) | 11.673 [9.101, 14.488] |
| body coverage under garment, completed (%) | 93.948 [93.716, 94.174] |
| recomposition PSNR (dB) | 33.419 [32.280, 34.596] |
| recomposition LPIPS | 0.023 [0.020, 0.026] |
| time per person (s) | 42.200 [40.493, 43.957] |

### By test set

| set | iou_upper_ours | iou_lower_ours | iou_upper_ours_indep | iou_lower_ours_indep | pen_after_pct | coverage_with_pct | recomp_psnr |
|---|---|---|---|---|---|---|---|
| A_deepfashion | 0.836 | 0.712 | 0.77 | 0.475 | 0.045 | 93.854 | 33.686 |
| B_lhm_real | 0.843 | 0.799 | 0.811 | 0.696 | 0.059 | 94.185 | 32.751 |

`fig_trackB_layers.jpg`: per person, front (top) and back (bottom): original avatar, semantic labels lifted to the Gaussians, body layer with the completed region under the garments, garment layers alone, and an edit (garments recoloured) to show they are independent layers.

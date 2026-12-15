# Stage 2 results (PS1 Track A)

Identity = cosine similarity between the photo and the render, AdaFace IR-101 (WebFace12M) unless marked ArcFace (insightface w600k_r50). Neither network is used in training (Stage 2 trains with CVLFace ArcFace IR-101 WebFace4M). *train yaws* = 0, +-15, +-30 (seen in training); *+-45* = never seen in training; *matched* = camera at the input photo's head pose; *held-out real* = camera at the head pose of a second real photo of the same person, compared against that photo (Set A only).


## Main results, subset: all

| method | n | ada_train | ada_45 | ada_matched | ada_heldout | arc_train | arc_45 | arc_heldout | det_rate | nme_matched | lpips_matched | view_consistency | n_gaussians | fps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LHM-MINI baseline | 28 | 0.199 | 0.136 | 0.243 | 0.132 | 0.200 | 0.150 | 0.124 | 1.000 | 0.040 | 0.136 | 0.592 | 20000.000 | 510.026 |
| + photometric anchor only | 28 | 0.501 | 0.253 | 0.774 | 0.364 | 0.502 | 0.270 | 0.361 | 1.000 | 0.024 | 0.051 | 0.552 | 34398.071 | 351.008 |
| + identity loss (no EOT) | 28 | 0.755 | 0.499 | 0.739 | 0.596 | 0.771 | 0.514 | 0.605 | 1.000 | 0.039 | 0.157 | 0.715 | 34398.071 | 348.671 |
| + identity loss + EOT | 28 | 0.836 | 0.653 | 0.825 | 0.690 | 0.845 | 0.668 | 0.685 | 1.000 | 0.038 | 0.153 | 0.798 | 34398.071 | 346.341 |
| Ours-base | 28 | 0.849 | 0.652 | 0.845 | 0.699 | 0.856 | 0.675 | 0.689 | 1.000 | 0.031 | 0.106 | 0.799 | 34398.071 | 352.746 |
| Ours-base w/o head densification | 28 | 0.822 | 0.617 | 0.830 | 0.671 | 0.836 | 0.639 | 0.669 | 1.000 | 0.032 | 0.131 | 0.777 | 20000.000 | 449.223 |
| Ours-base, colours only (no offsets) | 28 | 0.763 | 0.526 | 0.759 | 0.607 | 0.783 | 0.556 | 0.623 | 1.000 | 0.038 | 0.141 | 0.726 | 34398.071 | 346.012 |
| Ours-base, frontal view only | 28 | 0.677 | 0.351 | 0.815 | 0.452 | 0.694 | 0.374 | 0.458 | 1.000 | 0.030 | 0.099 | 0.592 | 34398.071 | 349.876 |
| Ours-base + graph low-pass | 28 | 0.746 | 0.513 | 0.752 | 0.587 | 0.764 | 0.543 | 0.614 | 1.000 | 0.038 | 0.126 | 0.719 | 34398.071 | 348.409 |
| Ours-base + resolution EOT | 28 | 0.836 | 0.662 | 0.829 | 0.693 | 0.843 | 0.682 | 0.682 | 1.000 | 0.033 | 0.110 | 0.801 | 34398.071 | 344.696 |
| Ours-robust (base + low-pass + res. EOT) | 28 | 0.711 | 0.509 | 0.723 | 0.565 | 0.735 | 0.547 | 0.594 | 1.000 | 0.036 | 0.125 | 0.720 | 34398.071 | 346.842 |

## Main results, subset: A_deepfashion

| method | n | ada_train | ada_45 | ada_matched | ada_heldout | arc_train | arc_45 | arc_heldout | det_rate | nme_matched | lpips_matched | view_consistency | n_gaussians | fps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LHM-MINI baseline | 20 | 0.154 | 0.103 | 0.186 | 0.132 | 0.158 | 0.113 | 0.124 | 1.000 | 0.041 | 0.147 | 0.586 | 20000.000 | 509.311 |
| + photometric anchor only | 20 | 0.485 | 0.218 | 0.767 | 0.364 | 0.488 | 0.234 | 0.361 | 1.000 | 0.024 | 0.058 | 0.538 | 34462.400 | 347.595 |
| + identity loss (no EOT) | 20 | 0.750 | 0.480 | 0.738 | 0.596 | 0.770 | 0.501 | 0.605 | 1.000 | 0.041 | 0.165 | 0.705 | 34462.400 | 347.312 |
| + identity loss + EOT | 20 | 0.836 | 0.648 | 0.825 | 0.690 | 0.848 | 0.665 | 0.685 | 1.000 | 0.039 | 0.158 | 0.795 | 34462.400 | 346.445 |
| Ours-base | 20 | 0.850 | 0.643 | 0.841 | 0.699 | 0.858 | 0.669 | 0.689 | 1.000 | 0.033 | 0.114 | 0.797 | 34462.400 | 353.138 |
| Ours-base w/o head densification | 20 | 0.817 | 0.605 | 0.821 | 0.671 | 0.830 | 0.628 | 0.669 | 1.000 | 0.033 | 0.143 | 0.772 | 20000.000 | 448.303 |
| Ours-base, colours only (no offsets) | 20 | 0.759 | 0.507 | 0.755 | 0.607 | 0.780 | 0.541 | 0.623 | 1.000 | 0.038 | 0.148 | 0.719 | 34462.400 | 344.273 |
| Ours-base, frontal view only | 20 | 0.660 | 0.320 | 0.808 | 0.452 | 0.682 | 0.345 | 0.458 | 1.000 | 0.031 | 0.109 | 0.578 | 34462.400 | 352.563 |
| Ours-base + graph low-pass | 20 | 0.742 | 0.493 | 0.746 | 0.587 | 0.762 | 0.529 | 0.614 | 1.000 | 0.037 | 0.136 | 0.711 | 34462.400 | 348.569 |
| Ours-base + resolution EOT | 20 | 0.834 | 0.651 | 0.828 | 0.693 | 0.842 | 0.672 | 0.682 | 1.000 | 0.033 | 0.121 | 0.797 | 34462.400 | 342.058 |
| Ours-robust (base + low-pass + res. EOT) | 20 | 0.701 | 0.486 | 0.715 | 0.565 | 0.727 | 0.531 | 0.594 | 1.000 | 0.035 | 0.135 | 0.712 | 34462.400 | 347.477 |

## Main results, subset: B_lhm_real

| method | n | ada_train | ada_45 | ada_matched | ada_heldout | arc_train | arc_45 | arc_heldout | det_rate | nme_matched | lpips_matched | view_consistency | n_gaussians | fps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LHM-MINI baseline | 8 | 0.311 | 0.219 | 0.386 |  | 0.307 | 0.244 |  | 1.000 | 0.038 | 0.109 | 0.606 | 20000.000 | 511.815 |
| + photometric anchor only | 8 | 0.543 | 0.340 | 0.792 |  | 0.538 | 0.360 |  | 1.000 | 0.026 | 0.034 | 0.586 | 34237.250 | 359.542 |
| + identity loss (no EOT) | 8 | 0.766 | 0.547 | 0.740 |  | 0.774 | 0.545 |  | 1.000 | 0.035 | 0.138 | 0.740 | 34237.250 | 352.069 |
| + identity loss + EOT | 8 | 0.836 | 0.664 | 0.826 |  | 0.837 | 0.676 |  | 1.000 | 0.037 | 0.139 | 0.804 | 34237.250 | 346.082 |
| Ours-base | 8 | 0.848 | 0.674 | 0.856 |  | 0.852 | 0.691 |  | 1.000 | 0.027 | 0.084 | 0.804 | 34237.250 | 351.767 |
| Ours-base w/o head densification | 8 | 0.834 | 0.644 | 0.852 |  | 0.848 | 0.668 |  | 1.000 | 0.032 | 0.100 | 0.789 | 20000.000 | 451.523 |
| Ours-base, colours only (no offsets) | 8 | 0.774 | 0.572 | 0.771 |  | 0.791 | 0.594 |  | 1.000 | 0.039 | 0.121 | 0.742 | 34237.250 | 350.361 |
| Ours-base, frontal view only | 8 | 0.718 | 0.428 | 0.831 |  | 0.725 | 0.447 |  | 1.000 | 0.025 | 0.075 | 0.627 | 34237.250 | 343.160 |
| Ours-base + graph low-pass | 8 | 0.756 | 0.562 | 0.766 |  | 0.768 | 0.578 |  | 1.000 | 0.040 | 0.103 | 0.740 | 34237.250 | 348.007 |
| Ours-base + resolution EOT | 8 | 0.841 | 0.689 | 0.833 |  | 0.847 | 0.706 |  | 1.000 | 0.033 | 0.082 | 0.811 | 34237.250 | 351.290 |
| Ours-robust (base + low-pass + res. EOT) | 8 | 0.735 | 0.566 | 0.743 |  | 0.754 | 0.585 |  | 1.000 | 0.036 | 0.101 | 0.742 | 34237.250 | 345.253 |

Reference (Set A): identity between the two *real* photos of each person: AdaFace 0.815, ArcFace 0.794.


## Robustness checks (all subjects; held-out columns = Set A)

*ada* = AdaFace on the rendered crop; *ada_blur* = AdaFace after a sigma-2 px Gaussian blur of both render and photo (stronger than any blur seen in training); *mbf* = insightface MobileFaceNet, an architecture unrelated to the training network; *speckle* = fine-scale chroma / luminance energy of the face (lower = cleaner, no network involved). A real identity gain should survive the blur and the change of network.

| method | ada_train | ada_blur_train | mbf_train | ada_45 | ada_blur_45 | mbf_45 | ada_heldout | ada_blur_heldout | mbf_heldout | speckle |
|---|---|---|---|---|---|---|---|---|---|---|
| LHM-MINI baseline | 0.199 | 0.254 | 0.266 | 0.136 | 0.167 | 0.205 | 0.132 | 0.181 | 0.196 | 0.193 |
| + photometric anchor only | 0.501 | 0.546 | 0.549 | 0.253 | 0.288 | 0.331 | 0.364 | 0.382 | 0.418 | 0.187 |
| + identity loss (no EOT) | 0.755 | 0.608 | 0.659 | 0.499 | 0.400 | 0.474 | 0.596 | 0.449 | 0.507 | 0.285 |
| + identity loss + EOT | 0.836 | 0.720 | 0.731 | 0.653 | 0.525 | 0.581 | 0.690 | 0.574 | 0.595 | 0.281 |
| Ours-base | 0.849 | 0.750 | 0.763 | 0.652 | 0.548 | 0.595 | 0.699 | 0.595 | 0.628 | 0.275 |
| Ours-base w/o head densification | 0.822 | 0.743 | 0.760 | 0.617 | 0.531 | 0.582 | 0.671 | 0.599 | 0.614 | 0.269 |
| Ours-base, colours only (no offsets) | 0.763 | 0.686 | 0.682 | 0.526 | 0.468 | 0.504 | 0.607 | 0.529 | 0.537 | 0.341 |
| Ours-base, frontal view only | 0.677 | 0.627 | 0.651 | 0.351 | 0.347 | 0.398 | 0.452 | 0.427 | 0.476 | 0.262 |
| Ours-base + graph low-pass | 0.746 | 0.687 | 0.668 | 0.513 | 0.477 | 0.494 | 0.587 | 0.542 | 0.543 | 0.226 |
| Ours-base + resolution EOT | 0.836 | 0.787 | 0.760 | 0.662 | 0.603 | 0.606 | 0.693 | 0.630 | 0.624 | 0.277 |
| Ours-robust (base + low-pass + res. EOT) | 0.711 | 0.725 | 0.659 | 0.509 | 0.527 | 0.497 | 0.565 | 0.566 | 0.537 | 0.224 |

References: real-photo vs real-photo (Set A) AdaFace-blur 0.756, MobileFaceNet 0.760, speckle index of the real input photos 0.163.


## Change vs baseline (paired over subjects, mean and bootstrap 95% CI)

A CI that does not contain 0 is a reliable change. For LPIPS and speckle lower is better.

| method | metric | delta | ci_low | ci_high | n | frac_subjects_improved |
|---|---|---|---|---|---|---|
| + photometric anchor only | ada_train | 0.302 | 0.263 | 0.340 | 28 | 1.000 |
| + photometric anchor only | ada_45 | 0.116 | 0.090 | 0.144 | 28 | 0.929 |
| + photometric anchor only | ada_matched | 0.531 | 0.482 | 0.580 | 28 | 1.000 |
| + photometric anchor only | ada_heldout | 0.233 | 0.172 | 0.293 | 20 | 0.950 |
| + photometric anchor only | arc_45 | 0.120 | 0.089 | 0.149 | 28 | 0.929 |
| + photometric anchor only | arc_heldout | 0.237 | 0.176 | 0.297 | 20 | 0.900 |
| + photometric anchor only | lpips_matched | -0.086 | -0.098 | -0.074 | 28 | 1.000 |
| + photometric anchor only | ada_blur_train | 0.292 | 0.250 | 0.333 | 28 | 1.000 |
| + photometric anchor only | ada_blur_45 | 0.121 | 0.091 | 0.152 | 28 | 0.964 |
| + photometric anchor only | ada_blur_heldout | 0.201 | 0.145 | 0.260 | 20 | 0.950 |
| + photometric anchor only | mbf_45 | 0.126 | 0.096 | 0.154 | 28 | 0.964 |
| + photometric anchor only | mbf_heldout | 0.222 | 0.160 | 0.283 | 20 | 0.850 |
| + photometric anchor only | speckle | -0.006 | -0.015 | 0.003 | 28 | 0.500 |
| + identity loss (no EOT) | ada_train | 0.556 | 0.515 | 0.595 | 28 | 1.000 |
| + identity loss (no EOT) | ada_45 | 0.363 | 0.336 | 0.389 | 28 | 1.000 |
| + identity loss (no EOT) | ada_matched | 0.496 | 0.442 | 0.548 | 28 | 1.000 |
| + identity loss (no EOT) | ada_heldout | 0.465 | 0.404 | 0.523 | 20 | 1.000 |
| + identity loss (no EOT) | arc_45 | 0.363 | 0.326 | 0.398 | 28 | 1.000 |
| + identity loss (no EOT) | arc_heldout | 0.481 | 0.420 | 0.541 | 20 | 1.000 |
| + identity loss (no EOT) | lpips_matched | 0.021 | 0.014 | 0.027 | 28 | 0.143 |
| + identity loss (no EOT) | ada_blur_train | 0.353 | 0.319 | 0.387 | 28 | 1.000 |
| + identity loss (no EOT) | ada_blur_45 | 0.233 | 0.204 | 0.259 | 28 | 1.000 |
| + identity loss (no EOT) | ada_blur_heldout | 0.268 | 0.218 | 0.319 | 20 | 1.000 |
| + identity loss (no EOT) | mbf_45 | 0.269 | 0.238 | 0.300 | 28 | 1.000 |
| + identity loss (no EOT) | mbf_heldout | 0.311 | 0.253 | 0.368 | 20 | 1.000 |
| + identity loss (no EOT) | speckle | 0.092 | 0.085 | 0.099 | 28 | 0.000 |
| + identity loss + EOT | ada_train | 0.637 | 0.594 | 0.680 | 28 | 1.000 |
| + identity loss + EOT | ada_45 | 0.516 | 0.486 | 0.547 | 28 | 1.000 |
| + identity loss + EOT | ada_matched | 0.582 | 0.531 | 0.633 | 28 | 1.000 |
| + identity loss + EOT | ada_heldout | 0.558 | 0.505 | 0.610 | 20 | 1.000 |
| + identity loss + EOT | arc_45 | 0.518 | 0.480 | 0.553 | 28 | 1.000 |
| + identity loss + EOT | arc_heldout | 0.561 | 0.500 | 0.620 | 20 | 1.000 |
| + identity loss + EOT | lpips_matched | 0.016 | 0.008 | 0.025 | 28 | 0.286 |
| + identity loss + EOT | ada_blur_train | 0.465 | 0.423 | 0.507 | 28 | 1.000 |
| + identity loss + EOT | ada_blur_45 | 0.358 | 0.329 | 0.386 | 28 | 1.000 |
| + identity loss + EOT | ada_blur_heldout | 0.393 | 0.334 | 0.450 | 20 | 1.000 |
| + identity loss + EOT | mbf_45 | 0.375 | 0.339 | 0.411 | 28 | 1.000 |
| + identity loss + EOT | mbf_heldout | 0.399 | 0.343 | 0.454 | 20 | 1.000 |
| + identity loss + EOT | speckle | 0.088 | 0.080 | 0.096 | 28 | 0.000 |
| Ours-base | ada_train | 0.650 | 0.607 | 0.694 | 28 | 1.000 |
| Ours-base | ada_45 | 0.516 | 0.486 | 0.547 | 28 | 1.000 |
| Ours-base | ada_matched | 0.602 | 0.550 | 0.654 | 28 | 1.000 |
| Ours-base | ada_heldout | 0.568 | 0.512 | 0.621 | 20 | 1.000 |
| Ours-base | arc_45 | 0.525 | 0.489 | 0.560 | 28 | 1.000 |
| Ours-base | arc_heldout | 0.565 | 0.503 | 0.624 | 20 | 1.000 |
| Ours-base | lpips_matched | -0.031 | -0.039 | -0.023 | 28 | 0.964 |
| Ours-base | ada_blur_train | 0.496 | 0.454 | 0.538 | 28 | 1.000 |
| Ours-base | ada_blur_45 | 0.381 | 0.350 | 0.410 | 28 | 1.000 |
| Ours-base | ada_blur_heldout | 0.414 | 0.351 | 0.477 | 20 | 1.000 |
| Ours-base | mbf_45 | 0.390 | 0.353 | 0.427 | 28 | 1.000 |
| Ours-base | mbf_heldout | 0.432 | 0.374 | 0.488 | 20 | 1.000 |
| Ours-base | speckle | 0.081 | 0.073 | 0.091 | 28 | 0.000 |
| Ours-base w/o head densification | ada_train | 0.623 | 0.582 | 0.664 | 28 | 1.000 |
| Ours-base w/o head densification | ada_45 | 0.480 | 0.450 | 0.510 | 28 | 1.000 |
| Ours-base w/o head densification | ada_matched | 0.587 | 0.539 | 0.636 | 28 | 1.000 |
| Ours-base w/o head densification | ada_heldout | 0.540 | 0.487 | 0.591 | 20 | 1.000 |
| Ours-base w/o head densification | arc_45 | 0.489 | 0.455 | 0.522 | 28 | 1.000 |
| Ours-base w/o head densification | arc_heldout | 0.545 | 0.493 | 0.597 | 20 | 1.000 |
| Ours-base w/o head densification | lpips_matched | -0.005 | -0.012 | 0.001 | 28 | 0.643 |
| Ours-base w/o head densification | ada_blur_train | 0.489 | 0.449 | 0.530 | 28 | 1.000 |
| Ours-base w/o head densification | ada_blur_45 | 0.364 | 0.331 | 0.395 | 28 | 1.000 |
| Ours-base w/o head densification | ada_blur_heldout | 0.418 | 0.353 | 0.480 | 20 | 1.000 |
| Ours-base w/o head densification | mbf_45 | 0.377 | 0.344 | 0.412 | 28 | 1.000 |
| Ours-base w/o head densification | mbf_heldout | 0.418 | 0.358 | 0.476 | 20 | 1.000 |
| Ours-base w/o head densification | speckle | 0.075 | 0.067 | 0.085 | 28 | 0.000 |
| Ours-base, colours only (no offsets) | ada_train | 0.564 | 0.521 | 0.605 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | ada_45 | 0.389 | 0.361 | 0.419 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | ada_matched | 0.517 | 0.464 | 0.568 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | ada_heldout | 0.475 | 0.417 | 0.532 | 20 | 1.000 |
| Ours-base, colours only (no offsets) | arc_45 | 0.406 | 0.370 | 0.441 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | arc_heldout | 0.500 | 0.440 | 0.556 | 20 | 1.000 |
| Ours-base, colours only (no offsets) | lpips_matched | 0.004 | -0.002 | 0.011 | 28 | 0.429 |
| Ours-base, colours only (no offsets) | ada_blur_train | 0.431 | 0.388 | 0.474 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | ada_blur_45 | 0.300 | 0.273 | 0.327 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | ada_blur_heldout | 0.348 | 0.285 | 0.412 | 20 | 1.000 |
| Ours-base, colours only (no offsets) | mbf_45 | 0.299 | 0.262 | 0.337 | 28 | 1.000 |
| Ours-base, colours only (no offsets) | mbf_heldout | 0.341 | 0.284 | 0.396 | 20 | 1.000 |
| Ours-base, colours only (no offsets) | speckle | 0.148 | 0.138 | 0.159 | 28 | 0.000 |
| Ours-base, frontal view only | ada_train | 0.478 | 0.439 | 0.516 | 28 | 1.000 |
| Ours-base, frontal view only | ada_45 | 0.215 | 0.191 | 0.238 | 28 | 1.000 |
| Ours-base, frontal view only | ada_matched | 0.572 | 0.514 | 0.627 | 28 | 1.000 |
| Ours-base, frontal view only | ada_heldout | 0.320 | 0.251 | 0.389 | 20 | 1.000 |
| Ours-base, frontal view only | arc_45 | 0.224 | 0.196 | 0.250 | 28 | 1.000 |
| Ours-base, frontal view only | arc_heldout | 0.334 | 0.263 | 0.406 | 20 | 1.000 |
| Ours-base, frontal view only | lpips_matched | -0.037 | -0.045 | -0.029 | 28 | 0.964 |
| Ours-base, frontal view only | ada_blur_train | 0.373 | 0.334 | 0.413 | 28 | 1.000 |
| Ours-base, frontal view only | ada_blur_45 | 0.180 | 0.155 | 0.205 | 28 | 1.000 |
| Ours-base, frontal view only | ada_blur_heldout | 0.246 | 0.195 | 0.298 | 20 | 1.000 |
| Ours-base, frontal view only | mbf_45 | 0.193 | 0.168 | 0.220 | 28 | 1.000 |
| Ours-base, frontal view only | mbf_heldout | 0.280 | 0.218 | 0.344 | 20 | 1.000 |
| Ours-base, frontal view only | speckle | 0.069 | 0.060 | 0.077 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_train | 0.547 | 0.505 | 0.588 | 28 | 1.000 |
| Ours-base + graph low-pass | ada_45 | 0.377 | 0.351 | 0.402 | 28 | 1.000 |
| Ours-base + graph low-pass | ada_matched | 0.509 | 0.456 | 0.559 | 28 | 1.000 |
| Ours-base + graph low-pass | ada_heldout | 0.455 | 0.400 | 0.506 | 20 | 1.000 |
| Ours-base + graph low-pass | arc_45 | 0.393 | 0.359 | 0.425 | 28 | 1.000 |
| Ours-base + graph low-pass | arc_heldout | 0.490 | 0.434 | 0.545 | 20 | 1.000 |
| Ours-base + graph low-pass | lpips_matched | -0.010 | -0.018 | -0.001 | 28 | 0.821 |
| Ours-base + graph low-pass | ada_blur_train | 0.432 | 0.391 | 0.474 | 28 | 1.000 |
| Ours-base + graph low-pass | ada_blur_45 | 0.310 | 0.277 | 0.340 | 28 | 1.000 |
| Ours-base + graph low-pass | ada_blur_heldout | 0.361 | 0.294 | 0.425 | 20 | 1.000 |
| Ours-base + graph low-pass | mbf_45 | 0.289 | 0.255 | 0.321 | 28 | 1.000 |
| Ours-base + graph low-pass | mbf_heldout | 0.347 | 0.296 | 0.396 | 20 | 1.000 |
| Ours-base + graph low-pass | speckle | 0.033 | 0.029 | 0.037 | 28 | 0.000 |
| Ours-base + resolution EOT | ada_train | 0.637 | 0.593 | 0.681 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_45 | 0.526 | 0.494 | 0.558 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_matched | 0.586 | 0.532 | 0.638 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_heldout | 0.561 | 0.504 | 0.617 | 20 | 1.000 |
| Ours-base + resolution EOT | arc_45 | 0.531 | 0.495 | 0.566 | 28 | 1.000 |
| Ours-base + resolution EOT | arc_heldout | 0.558 | 0.500 | 0.616 | 20 | 1.000 |
| Ours-base + resolution EOT | lpips_matched | -0.027 | -0.032 | -0.021 | 28 | 0.929 |
| Ours-base + resolution EOT | ada_blur_train | 0.532 | 0.489 | 0.576 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_blur_45 | 0.436 | 0.406 | 0.465 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_blur_heldout | 0.449 | 0.387 | 0.509 | 20 | 1.000 |
| Ours-base + resolution EOT | mbf_45 | 0.401 | 0.364 | 0.438 | 28 | 1.000 |
| Ours-base + resolution EOT | mbf_heldout | 0.428 | 0.366 | 0.487 | 20 | 1.000 |
| Ours-base + resolution EOT | speckle | 0.084 | 0.076 | 0.092 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_train | 0.512 | 0.472 | 0.551 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_45 | 0.373 | 0.350 | 0.394 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_matched | 0.480 | 0.428 | 0.529 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_heldout | 0.433 | 0.379 | 0.482 | 20 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | arc_45 | 0.396 | 0.365 | 0.426 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | arc_heldout | 0.470 | 0.419 | 0.521 | 20 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | lpips_matched | -0.011 | -0.019 | -0.003 | 28 | 0.821 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_train | 0.470 | 0.429 | 0.512 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_45 | 0.360 | 0.331 | 0.387 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_heldout | 0.385 | 0.324 | 0.442 | 20 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | mbf_45 | 0.292 | 0.256 | 0.326 | 28 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | mbf_heldout | 0.341 | 0.288 | 0.390 | 20 | 1.000 |
| Ours-robust (base + low-pass + res. EOT) | speckle | 0.031 | 0.027 | 0.036 | 28 | 0.000 |

## Robust variants: change vs Ours-base (paired, bootstrap 95% CI)

| method | metric | delta | ci_low | ci_high | n | frac_subjects_improved |
|---|---|---|---|---|---|---|
| Ours-base + graph low-pass | ada_train | -0.103 | -0.113 | -0.094 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_45 | -0.139 | -0.153 | -0.126 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_matched | -0.093 | -0.107 | -0.079 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_heldout | -0.113 | -0.134 | -0.093 | 20 | 0.000 |
| Ours-base + graph low-pass | arc_45 | -0.132 | -0.147 | -0.117 | 28 | 0.000 |
| Ours-base + graph low-pass | arc_heldout | -0.075 | -0.093 | -0.057 | 20 | 0.100 |
| Ours-base + graph low-pass | lpips_matched | 0.021 | 0.016 | 0.025 | 28 | 0.107 |
| Ours-base + graph low-pass | ada_blur_train | -0.064 | -0.074 | -0.054 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_blur_45 | -0.071 | -0.084 | -0.059 | 28 | 0.000 |
| Ours-base + graph low-pass | ada_blur_heldout | -0.053 | -0.070 | -0.035 | 20 | 0.100 |
| Ours-base + graph low-pass | mbf_45 | -0.101 | -0.113 | -0.089 | 28 | 0.000 |
| Ours-base + graph low-pass | mbf_heldout | -0.086 | -0.099 | -0.072 | 20 | 0.000 |
| Ours-base + graph low-pass | speckle | -0.049 | -0.057 | -0.042 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_train | -0.014 | -0.021 | -0.006 | 28 | 0.143 |
| Ours-base + resolution EOT | ada_45 | 0.010 | -0.001 | 0.020 | 28 | 0.714 |
| Ours-base + resolution EOT | ada_matched | -0.016 | -0.025 | -0.007 | 28 | 0.107 |
| Ours-base + resolution EOT | ada_heldout | -0.007 | -0.020 | 0.006 | 20 | 0.400 |
| Ours-base + resolution EOT | arc_45 | 0.007 | -0.004 | 0.017 | 28 | 0.714 |
| Ours-base + resolution EOT | arc_heldout | -0.007 | -0.023 | 0.010 | 20 | 0.350 |
| Ours-base + resolution EOT | lpips_matched | 0.004 | 0.001 | 0.008 | 28 | 0.321 |
| Ours-base + resolution EOT | ada_blur_train | 0.036 | 0.029 | 0.044 | 28 | 0.964 |
| Ours-base + resolution EOT | ada_blur_45 | 0.055 | 0.046 | 0.064 | 28 | 1.000 |
| Ours-base + resolution EOT | ada_blur_heldout | 0.034 | 0.017 | 0.054 | 20 | 0.850 |
| Ours-base + resolution EOT | mbf_45 | 0.011 | 0.002 | 0.020 | 28 | 0.643 |
| Ours-base + resolution EOT | mbf_heldout | -0.004 | -0.017 | 0.008 | 20 | 0.550 |
| Ours-base + resolution EOT | speckle | 0.002 | -0.001 | 0.006 | 28 | 0.357 |
| Ours-robust (base + low-pass + res. EOT) | ada_train | -0.139 | -0.153 | -0.125 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_45 | -0.143 | -0.163 | -0.125 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_matched | -0.122 | -0.139 | -0.106 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | ada_heldout | -0.134 | -0.154 | -0.115 | 20 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | arc_45 | -0.128 | -0.145 | -0.113 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | arc_heldout | -0.095 | -0.116 | -0.070 | 20 | 0.050 |
| Ours-robust (base + low-pass + res. EOT) | lpips_matched | 0.020 | 0.015 | 0.024 | 28 | 0.036 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_train | -0.026 | -0.035 | -0.016 | 28 | 0.107 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_45 | -0.021 | -0.033 | -0.009 | 28 | 0.250 |
| Ours-robust (base + low-pass + res. EOT) | ada_blur_heldout | -0.030 | -0.052 | -0.006 | 20 | 0.350 |
| Ours-robust (base + low-pass + res. EOT) | mbf_45 | -0.098 | -0.111 | -0.085 | 28 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | mbf_heldout | -0.092 | -0.107 | -0.076 | 20 | 0.000 |
| Ours-robust (base + low-pass + res. EOT) | speckle | -0.050 | -0.058 | -0.043 | 28 | 1.000 |

## AdaFace identity per yaw (all subjects)

| method | yaw-45 | yaw-30 | yaw-15 | yaw+0 | yaw+15 | yaw+30 | yaw+45 |
|---|---|---|---|---|---|---|---|
| LHM-MINI baseline | 0.138 | 0.166 | 0.211 | 0.231 | 0.215 | 0.172 | 0.135 |
| + photometric anchor only | 0.253 | 0.353 | 0.552 | 0.669 | 0.559 | 0.373 | 0.253 |
| + identity loss (no EOT) | 0.505 | 0.740 | 0.777 | 0.782 | 0.767 | 0.708 | 0.494 |
| + identity loss + EOT | 0.651 | 0.825 | 0.843 | 0.847 | 0.847 | 0.819 | 0.654 |
| Ours-base | 0.650 | 0.831 | 0.859 | 0.867 | 0.859 | 0.830 | 0.655 |
| Ours-base w/o head densification | 0.625 | 0.798 | 0.835 | 0.846 | 0.837 | 0.793 | 0.608 |
| Ours-base, colours only (no offsets) | 0.528 | 0.737 | 0.780 | 0.790 | 0.781 | 0.727 | 0.524 |
| Ours-base, frontal view only | 0.352 | 0.520 | 0.759 | 0.854 | 0.750 | 0.501 | 0.350 |
| Ours-base + graph low-pass | 0.505 | 0.712 | 0.759 | 0.774 | 0.769 | 0.715 | 0.521 |
| Ours-base + resolution EOT | 0.665 | 0.822 | 0.847 | 0.849 | 0.844 | 0.818 | 0.659 |
| Ours-robust (base + low-pass + res. EOT) | 0.508 | 0.680 | 0.728 | 0.738 | 0.729 | 0.678 | 0.510 |

## Stage 2 cost and size of the edits

| method | subjects | sec_per_subject | gaussians | head_gaussians | mean_abs_dcolour | mean_offset_mm |
|---|---|---|---|---|---|---|
| + photometric anchor only | 28 | 1.689 | 34398.071 | 19197.429 | 0.004 | 0.145 |
| + identity loss (no EOT) | 28 | 13.146 | 34398.071 | 19197.429 | 0.006 | 0.199 |
| + identity loss + EOT | 28 | 13.550 | 34398.071 | 19197.429 | 0.007 | 0.219 |
| Ours-base | 28 | 14.654 | 34398.071 | 19197.429 | 0.009 | 0.256 |
| Ours-base w/o head densification | 28 | 13.621 | 20000.000 | 4799.357 | 0.012 | 0.375 |
| Ours-base, colours only (no offsets) | 28 | 14.554 | 34398.071 | 19197.429 | 0.013 | 0.000 |
| Ours-base, frontal view only | 28 | 14.107 | 34398.071 | 19197.429 | 0.008 | 0.229 |
| Ours-base + graph low-pass | 28 | 15.821 | 34398.071 | 19197.429 | 0.013 | 0.397 |
| Ours-base + resolution EOT | 28 | 14.632 | 34398.071 | 19197.429 | 0.009 | 0.268 |
| Ours-robust (base + low-pass + res. EOT) | 28 | 15.725 | 34398.071 | 19197.429 | 0.013 | 0.397 |

`fig_qualitative.jpg`: for each person, one row per method (LHM = LHM-MINI baseline, base = Ours-base, robust = Ours-robust (base + low-pass + res. EOT)). Tiles: input photo crop, renders at yaw 0, +15, -15, +30, -30, +45, -45, pose-matched render, then (Set A) the held-out real photo and the render at its pose.

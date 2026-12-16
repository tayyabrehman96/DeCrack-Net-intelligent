# Final results

No new training in this step. Fair numbers use the v3 split, seed 776. Protocol numbers use the row split, seed 42.

## Fair benchmark

Crack type, test macro F1. Ours is the YOLO pipeline, three seeds. The base method is Phase A.

| Slice | n | Phase A | SegFormer-B2 | YOLO pipeline |
|---|---:|---:|---:|---:|
| All | 563 | 61.6 | 77.7 ± 1.4 | 80.9 ± 1.0 |
| RCD | 266 | 72.2 | 85.1 ± 1.8 | 92.5 ± 0.4 |
| RDD | 297 | 51.2 | 70.9 ± 1.7 | 72.7 ± 1.8 |

YOLO pipeline minus Phase A: 19.30, 95% interval 12.86 to 25.80.

Mask, 266 RCD real masks. Ours is SegFormer-B2. The base method is Phase A. Per-image Dice is the mean of each image's own Dice. Pooled Dice is one score from the summed intersection and summed pixel counts. The 95% interval is for the per-image Dice.

| Metric | Phase A | SegFormer-B2 | Starting weights |
|---|---:|---:|---|
| Dice, per image | 64.2 | 73.6 ± 0.7 | ImageNet ResNet-50; ImageNet MiT-B2 |
| Dice, pooled | 73.8 | 82.5 ± 0.8 | ImageNet ResNet-50; ImageNet MiT-B2 |
| IoU, per image | 51.6 | 61.4 ± 0.9 | ImageNet ResNet-50; ImageNet MiT-B2 |
| IoU, pooled | 58.5 | 70.3 ± 1.1 | ImageNet ResNet-50; ImageNet MiT-B2 |

Per-image Dice, SegFormer-B2 minus Phase A: 9.39, 95% interval 5.81 to 13.96.

Detection, RDD test n=297. Ours is YOLO11-s. The base method is the COCO-flip RetinaNet.

| Model | Starting weights | F1 at chosen confidence | F1 at 0.50 | mAP at 0.5 |
|---|---|---:|---:|---:|
| YOLO11-s | COCO yolo11s.pt | 46.1 ± 0.5 | 36.1 ± 0.7 | 41.0 ± 1.3 |
| RetinaNet COCO flip | COCO detector, new class head | 42.3 ± 0.5 | 40.5 ± 3.1 | 34.4 ± 0.5 |

YOLO minus RetinaNet, F1 at the chosen confidence: 3.73, interval 0.95 to 6.44.
F1 at 0.50: -4.42, interval -7.35 to -1.47.
mAP at 0.5: 6.59, interval 3.30 to 10.01.

## Protocol

Protocol rows are a single seed, seed 42. Test rows that share a source image with train: 1232 of 1500. The main label is the new largest-area label.

| Setting | Seed | Precision | Recall | F1 | Dice per image | Dice pooled | IoU per image | IoU pooled | Detection IoU | mAP at 0.5 | mAP at 0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Published Table 12 | — | 94.8 | 94.2 | 94.5 | 94.7 | — | 92.3 | — | — | — | — |
| Published Table 12, detection | — | 94.3 | 95.1 | 94.4 | — | — | — | — | 93.2 | — | — |
| Phase A, held-out 1,500 | single | 85.1 | 85.4 | 85.2 | 65.0 | 69.9 | 51.8 | 53.7 | — | — | — |
| SegFormer-B2, held-out 1,500 | single | 94.6 | 94.5 | 94.5 | 83.1 | 89.6 | 73.0 | 81.1 | — | — | — |
| YOLO pipeline, held-out 1,500 | single | 92.3 | 91.8 | 92.0 | — | — | — | — | — | — | — |
| YOLO, RDD detection, n=812, confidence 0.35 | single | 89.5 | 83.7 | 86.5 | — | — | — | — | — | 88.2 | 66.1 |
| Phase A, all 10,000 | single | 88.1 | 88.2 | 88.1 | 64.4 | 69.5 | 51.5 | 53.3 | — | — | — |
| SegFormer-B2, all 10,000 | single | 96.3 | 96.3 | 96.3 | 82.9 | 89.8 | 72.9 | 81.4 | — | — | — |
| Phase A, v3 clean | 42 | — | — | 61.6 | 64.2 | 73.8 | 51.6 | 58.5 | — | — | — |
| SegFormer-B2, v3 clean | 3 seeds | — | — | 77.7 ± 1.4 | 73.6 ± 0.7 | 82.5 ± 0.8 | 61.4 ± 0.9 | 70.3 ± 1.1 | — | — | — |

Published Table 12 Dice 94.7 and IoU 92.3 are the paper's single reported values, not a per-image and pooled pair. The published detection IoU is the paper's detection IoU.

Data version.

- RCD-IIUM: local Roboflow export, 1,877 files, vs 2,210 in the base paper.
- RDD2022: capped to 2,000 after type filtering, vs RDD2020 in the base paper.
- CRACK500: training only, official train and val, official test excluded, capped to the RCD real-mask training count.

Old first-box label, held-out F1: Phase A 79.4, SegFormer-B2 85.0. On all 10,000 rows: Phase A 80.6, SegFormer-B2 86.6.

## Notes

- The Phase A pooled-box head regresses one averaged box; not a RetinaNet.
- The 150-epoch Phase A check selected epoch 112. Validation composite 65.51 against 64.54 for 100 epochs, a gain of 0.97, so the 100-epoch checkpoint stays. It was not scored on the test set.
- Step 4 kept no variant. Plain SegFormer-B2 stays.
- RetinaNet note rows are the ImageNet 30-epoch run, the ImageNet 100-epoch SGD and Adam runs, and the COCO 30-epoch run. The base-method detector is the COCO horizontal-flip run.
- Ground-truth crops carry class information through box shape; the ceiling is an upper bound. Validation RDD macro F1 80.94 was not scored on the test set.

## Crack type, added

v3 test, new largest-area label, n=563. Phase A is seed 42. SegFormer-B2 and the YOLO pipeline are seeds 42, 1, and 2, mean ± sample standard deviation.

SegFormer-B2 minus Phase A, macro F1, both ImageNet: 16.12, 95% group-bootstrap interval 8.60 to 23.26. 1,000 resamples by group, seed 42, paired across the three SegFormer seeds. 351 groups. Recomputed from the prediction files and saved in recomputed_stats.json.

YOLO pipeline minus SegFormer-B2, macro F1: 3.19, 95% interval -0.10 to 7.14.
Validation rule, validation set only, n=504: our type model is the one with the higher mean validation macro F1 over seeds 42, 1, and 2. YOLO pipeline 81.0 vs SegFormer-B2 78.3.

McNemar, continuity-corrected, label true_new, n=563. One test per seed.

| Seed | vs Phase A, pipeline only | vs Phase A, Phase A only | p | vs SegFormer-B2, pipeline only | vs SegFormer-B2, SegFormer only | p |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 132 | 42 | 1.51e-11 | 48 | 42 | 0.598 |
| 1 | 134 | 45 | 4.79e-11 | 46 | 43 | 0.832 |
| 2 | 133 | 36 | 1.53e-13 | 64 | 40 | 0.024 |

Per-class F1.

| Model | Starting weights | Alligator | Longitudinal | Transverse |
|---|---|---:|---:|---:|
| Phase A | ImageNet ResNet-50 | 76.3 | 69.9 | 38.5 |
| SegFormer-B2 | ImageNet MiT-B2 | 86.2 ± 1.3 | 81.3 ± 1.7 | 65.5 ± 3.8 |
| YOLO pipeline | COCO yolo11s.pt | 86.1 ± 0.3 | 83.2 ± 1.1 | 73.3 ± 2.4 |

RDD per-country macro F1.

| Model | Starting weights | china_drone (32) | china_motorbike (29) | czech (11) | india (36) | japan (100) | norway (35) | united_states (54) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase A | ImageNet ResNet-50 | 33.0 | 79.7 | 60.0 | 47.3 | 38.0 | 25.7 | 32.0 |
| SegFormer-B2 | ImageNet MiT-B2 | 57.3 ± 9.8 | 80.7 ± 1.6 | 23.0 ± 2.6 | 49.9 ± 2.5 | 68.2 ± 3.7 | 34.5 ± 2.7 | 59.6 ± 5.4 |
| YOLO pipeline | COCO yolo11s.pt | 66.9 ± 15.7 | 82.0 ± 3.4 | 64.6 ± 25.2 | 53.1 ± 8.6 | 72.8 ± 1.9 | 45.4 ± 14.6 | 50.8 ± 7.6 |

## Detection, added

RDD test, n=297, seeds 42, 1, and 2. The F1 and mAP at 0.5 rows above are unchanged. F1 here uses each seed's validation-chosen confidence. AP50 and mAP at 0.5:0.95 are ranking scores.

| Model | Starting weights | mAP at 0.5:0.95 |
|---|---|---:|
| YOLO11-s | COCO yolo11s.pt | 17.5 ± 0.4 |
| RetinaNet COCO flip | COCO detector, new class head | 14.4 ± 0.3 |

Per-class F1 and AP50.

| Model | Starting weights | Alligator F1 | Alligator AP50 | Longitudinal F1 | Longitudinal AP50 | Transverse F1 | Transverse AP50 |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11-s | COCO yolo11s.pt | 49.8 ± 0.9 | 45.2 ± 1.5 | 44.6 ± 1.5 | 39.5 ± 0.6 | 46.1 ± 1.8 | 38.2 ± 2.3 |
| RetinaNet COCO flip | COCO detector, new class head | 48.4 ± 0.3 | 45.0 ± 0.8 | 42.6 ± 1.4 | 33.6 ± 1.1 | 36.0 ± 2.1 | 24.5 ± 2.3 |

Per-country F1 and mAP at 0.5.

| Country | n | YOLO11-s F1 | YOLO11-s mAP at 0.5 | RetinaNet F1 | RetinaNet mAP at 0.5 |
|---|---:|---:|---:|---:|---:|
| china_drone | 32 | 60.1 ± 2.4 | 53.9 ± 4.7 | 51.8 ± 1.2 | 43.2 ± 2.4 |
| china_motorbike | 29 | 50.7 ± 1.2 | 49.6 ± 2.5 | 47.3 ± 1.2 | 44.1 ± 2.7 |
| czech | 11 | 53.6 ± 8.4 | 42.7 ± 5.8 | 45.4 ± 2.2 | 40.9 ± 2.9 |
| india | 36 | 39.7 ± 3.2 | 22.5 ± 2.5 | 35.7 ± 2.0 | 20.2 ± 1.0 |
| japan | 100 | 46.3 ± 0.6 | 43.1 ± 1.1 | 44.3 ± 0.7 | 37.5 ± 0.5 |
| norway | 35 | 27.1 ± 3.0 | 15.9 ± 0.4 | 20.1 ± 0.4 | 9.2 ± 2.9 |
| united_states | 54 | 56.3 ± 1.1 | 37.1 ± 1.0 | 54.6 ± 0.7 | 35.2 ± 0.7 |

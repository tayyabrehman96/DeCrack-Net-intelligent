# Base paper Table 12 and our results, same layout

Base paper: Ashraf et al., Constr. Mater. 2024, Table 12 (PDF p.18, journal p.672), "with transformer".
All values are copied from the saved result files in Journal/experiments/results/. Percentages, higher is better.
Do not overwrite this file. Append new sections at the end.

## Table A. Fair benchmark: v3 clean split (seed 776), test scored once

Ours and the base method are trained and scored on the same leak-free split with the same script. Ours is 3 seeds (mean ± std).

| Task | Model | Precision | Recall | F1 | IoU | Dice | mAP@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Detection (RDD, n=297) | Base paper, published * | 94.3 | 95.1 | 94.4 | 93.2 | – | – |
| | Base method rebuilt: RetinaNet ResNet-50-FPN, COCO | 45.8 ± 1.5 | 39.4 ± 0.5 | 42.3 ± 0.5 | 72.8 ± 0.3 | – | 34.4 ± 0.5 |
| | **Ours: YOLO11-s, COCO** | **48.1 ± 1.7** | **44.3 ± 2.5** | **46.1 ± 0.5** | **73.4 ± 0.8** | – | **41.0 ± 1.3** |
| Classification (n=563) | Base paper, published * | 94.8 | 94.2 | 94.5 | – | – | – |
| | Base method rebuilt: Phase A (ResNet-50 + FPN + ViT), seed 42 | 62.0 | 62.2 | 61.6 | – | – | – |
| | **Ours: YOLO pipeline** | **80.8 ± 1.0** | **81.0 ± 1.0** | **80.9 ± 1.0** | – | – | – |
| | Ours, ImageNet only: SegFormer-B2 | 77.5 ± 1.4 | 78.0 ± 1.4 | 77.7 ± 1.4 | – | – | – |
| Segmentation (RCD, n=266) | Base paper, published * | 91.5 | 90.7 | – | 92.3 | 94.7 | – |
| | Base method rebuilt: Phase A, per image | 67.3 | 72.6 | – | 51.6 | 64.2 | – |
| | Base method rebuilt: Phase A, pooled | 78.9 | 69.4 | – | 58.5 | 73.8 | – |
| | **Ours: SegFormer-B2, per image** | **76.5 ± 1.1** | **77.2 ± 0.9** | – | **61.4 ± 0.9** | **73.6 ± 0.7** | – |
| | **Ours: SegFormer-B2, pooled** | **83.7 ± 1.4** | **81.4 ± 1.2** | – | **70.3 ± 1.1** | **82.5 ± 0.8** | – |

\* Published values come from the base paper's own protocol (all 10,000 augmented rows, training rows included). Reference only, not a comparable row.

Differences, ours minus base method rebuilt, 95% group-bootstrap interval:
- Classification macro F1: +19.3 (+12.9 to +25.8). McNemar p ≤ 5×10⁻¹¹ for each seed. SegFormer-B2 (both ImageNet): +16.1 (+8.6 to +23.3).
- Segmentation Dice per image: +9.4 (+5.8 to +14.0).
- Detection mAP@0.5: +6.6 (+3.3 to +10.0). F1 at each model's validation-chosen confidence: +3.7 (+1.0 to +6.4).

## Table B. The base paper's protocol, rebuilt with journal code (single seed, 42)

Images balanced to 10,000 rows (3,200 / 3,600 / 3,200), then a random 70/15/15 row split. 1,232 of the 1,500 test rows share a source image with training. "All 10,000" includes the training rows, as in base paper Fig. 5.

| Task | Model, evaluation rows | Precision | Recall | F1 | IoU | Dice | mAP@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Detection | Base paper, published | 94.3 | 95.1 | 94.4 | 93.2 | – | – |
| | Ours: YOLO pipeline detector, held-out RDD (812) | 89.6 | 83.9 | 86.6 | 87.0 | – | 88.2 |
| | Ours: YOLO pipeline detector, held-out RCD + RDD (1,500) | 90.1 | 88.5 | 89.3 | 88.4 | – | 91.9 |
| | Ours: YOLO pipeline detector, held-out RCD (688) | 90.8 | 96.0 | 93.3 | 90.4 | – | 97.0 |
| | **Ours: YOLO pipeline detector, all 10,000, RCD + RDD** | **94.2** | **92.7** | **93.4** | **89.5** | – | **95.5** |
| | Ours: YOLO pipeline detector, all rows, RCD (4,467) | 93.3 | 97.1 | 95.2 | 91.6 | – | 98.5 |
| | Ours: YOLO pipeline detector, all rows, RDD (5,533) | 94.7 | 90.1 | 92.4 | 88.2 | – | 93.6 |
| Classification | Base paper, published | 94.8 | 94.2 | 94.5 | – | – | – |
| | Base method rebuilt: Phase A, held-out 1,500 | 85.1 | 85.4 | 85.2 | – | – | – |
| | **Ours: SegFormer-B2, held-out 1,500** | **94.6** | **94.5** | **94.5** | – | – | – |
| | Ours: YOLO pipeline, held-out 1,500 | 92.3 | 91.8 | 92.0 | – | – | – |
| | Base method rebuilt: Phase A, all 10,000 | 88.1 | 88.2 | 88.1 | – | – | – |
| | **Ours: SegFormer-B2, all 10,000** | **96.3** | **96.3** | **96.3** | – | – | – |
| Segmentation | Base paper, published | 91.5 | 90.7 | – | 92.3 | 94.7 | – |
| | Base method rebuilt: Phase A, held-out, per image / pooled | 69.3 / 80.1 | 70.3 / 61.9 | – | 51.8 / 53.7 | 65.0 / 69.9 | – |
| | **Ours: SegFormer-B2, held-out, per image / pooled** | **81.7 / 88.9** | **86.4 / 90.3** | – | **73.0 / 81.1** | **83.1 / 89.6** | – |
| | Base method rebuilt: Phase A, all 10,000, per image / pooled | – | – | – | 51.5 / 53.3 | 64.4 / 69.5 | – |
| | Ours: SegFormer-B2, all 10,000, per image / pooled | – | – | – | 72.9 / 81.4 | 82.9 / 89.8 | – |

Detection uses IoU ≥ 0.5, one-to-one matching, confidence 0.35 chosen on protocol validation. Detection IoU = mean IoU of matched boxes. RCD boxes are polygon bounding boxes.

Notes:
- The base paper's segmentation precision 91.5 and recall 90.7 cap Dice at 91.1; its reported Dice 94.7 and IoU 92.3 exceed that cap.
- The base paper does not state its segmentation averaging, detection IoU threshold or matching rule.
- Labels: new largest-area label. Data versions: RCD-IIUM Roboflow export (1,877 files) vs 2,210 in the base paper; RDD2022 vs RDD2020; CRACK500 training only.

## Step 9 (appended)

Step 9 is complete. No segmentation variant passed validation, so no new model was trained on the protocol split and the test set was not scored.

## Segmentation, v3 validation

Baseline is Step 3 SegFormer-B2, mean of seeds 42, 1, and 2, on 209 RCD real masks. A variant needed validation RCD Dice of at least 75.92 and validation macro F1 of at least 77.34.

| Variant | Best epoch | Val RCD Dice | Val macro F1 | Kept |
|---|---:|---:|---:|---|
| Step 3 SegFormer-B2, 3 seeds | — | 74.42 | 78.34 | baseline |
| S1, SegFormer-B2 at 640 px | 33 | 73.19 | 77.41 | no |
| S2, SegFormer-B3 at 512 px | 31 | 75.82 | 77.06 | no |
| S3, CRACK500 tiled to native 512 | 25 | 74.81 | 78.42 | no |

Published Table 12, the single reported values: precision 94.8, recall 94.2, F1 94.5, Dice 94.7, IoU 92.3. Step 9 adds no held-out row beside it.

## Detection, protocol YOLO at confidence 0.35

The checkpoint is the protocol YOLO pipeline, seed 42. RCD boxes are the polygon bounding boxes. The all-rows block includes the training rows. The published detection row is precision 94.3, recall 95.1, F1 94.4, IoU 93.2.

| Slice | n | Precision | Recall | F1 | Mean matched IoU | mAP at 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Published Table 12, detection | — | 94.3 | 95.1 | 94.4 | 93.2 | — |
| Held-out, RCD + RDD | 1,500 | 90.1 | 88.5 | 89.3 | 88.4 | 91.9 |
| Held-out, RCD | 688 | 90.8 | 96.0 | 93.3 | 90.4 | 97.0 |
| Held-out, RDD | 812 | 89.6 | 83.9 | 86.6 | 87.0 | 88.2 |
| All 10,000, RCD + RDD | 10,000 | 94.2 | 92.7 | 93.4 | 89.5 | 95.5 |
| All rows, RCD | 4,467 | 93.3 | 97.1 | 95.2 | 91.6 | 98.5 |
| All rows, RDD | 5,533 | 94.7 | 90.1 | 92.4 | 88.2 | 93.6 |

## Step 10 (appended)

Step 10 is not finished. The detector decision is complete. The mask model passed its validation rule, then the server lost the GPU driver during seed 1. Seeds 1 and 2 were not scored, the protocol split was not trained, and the CRACK500 official test was not scored.

## A. YOLO11-m, v3 validation, seed 42

Split `split_manifests_grouped_v3`, seed 776. RDD validation n=295. The keep score is our own scorer's mAP at IoU 0.5, not the Ultralytics mixed-validation number. The bar is the YOLO11-s mean of seeds 42, 1, and 2, plus 2.0. Those three scores are 45.78, 43.93, and 43.99.

| Model | Val RDD mAP at 0.5 | Keep bar | Kept |
|---|---:|---:|---|
| YOLO11-s, three seeds | 44.57 | — | baseline |
| YOLO11-m, seed 42, batch 4, 640 px, 100 epochs | 43.69 | 46.57 | no |

YOLO11-m was not kept. The test set was not scored. Seeds 1 and 2 were not trained. The protocol split was not trained. Ultralytics reported a mixed RCD+RDD validation mAP at 0.5 of 48.77 at epoch 101. That number was not used for the keep decision.

## B. SegFormer-B3 mask only, v3 validation, seed 42

512 px, CRACK500 images over 1024 px tiled to native 512, segmentation loss only, 40 epochs. Validation RCD Dice per image, 209 real masks. The bar is 75.92. There is no crack-type rule.

| Model | Best epoch | Val RCD Dice | Threshold | Kept |
|---|---:|---:|---:|---|
| Step 3 SegFormer-B2, three-seed mean | — | 74.42 | — | baseline |
| SegFormer-B3 mask only, seed 42 | 36 | 79.67 | 0.40 | yes, validation only |

Seed 42 cleared the validation rule. The test set has not been scored. Seed 1 reached epoch 36 of 40 and the log ends there, with no validation summary. Seed 2 did not start. The protocol split was not trained.

## C. CRACK500 official test

Not scored. It waits until the mask decision file exists.

## Step 11 (appended)

Step 11 is complete. Every job ran on GPU 0 only. Test scores were not used to choose a model. The v3 split is `split_manifests_grouped_v3`, seed 776. The protocol split is `split_manifests_mdpi_protocol`, seed 42.

## A. SegFormer-B3 mask only, v3 test, seeds 42, 1, and 2

RCD real masks, n=266. Mean ± standard deviation. The validation bar was 75.92 RCD Dice, n=209. Seed 42 passed it at epoch 36 (79.67, threshold 0.40). Seeds 1 and 2 also finished: validation Dice 79.73 at epoch 38 and 79.95 at epoch 39.

| Metric | Per image | Pooled |
|---|---:|---:|
| Dice | 78.49 ± 0.55 | 87.28 ± 0.29 |
| IoU | 67.83 ± 0.49 | 77.43 ± 0.45 |
| Precision | 81.06 ± 0.59 | 88.49 ± 0.75 |
| Recall | 81.24 ± 1.03 | 86.11 ± 1.19 |

Group bootstrap, 1,000 draws, seed 42, 266 images in 54 groups. B3 mask-only minus Phase A, per-image Dice: +14.28 (10.15 to 19.53). B3 mask-only minus Step 3 SegFormer-B2, seeds paired: +4.89 (3.88 to 6.16).

## B. CRACK500 official test, inference only

1,324 images, resized to 512 px. Official train images were used in training. Official val images were in the training pool. Official test images were excluded from training. Per-image pixel F1 and per-image Dice are the same number.

| Model | Threshold | Precision | Recall | F1 / Dice | IoU | Pooled Dice | Pooled IoU | ODS F1 | OIS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 3 SegFormer-B2, seed 42 | 0.30 | 61.02 | 80.52 | 67.09 | 52.18 | 70.19 | 54.07 | 67.37 at 0.44 | 71.33 |
| B3 mask-only, seed 42 | 0.40 | 65.74 | 78.40 | 68.30 | 53.94 | 70.37 | 54.28 | 68.32 at 0.45 | 72.79 |

Pooled precision and recall are 62.06 / 80.76 for SegFormer-B2 and 63.68 / 78.62 for B3.

## C. Latency, one Quadro RTX 4000

Batch 1, fp32, 100 warm-up images, then 500 timed v3 test images. The two models run one after the other. The total is the sum.

| Model | ms per image | Parameters |
|---|---:|---:|
| YOLO11-s, type and boxes | 11.31 | 9,428,953 |
| SegFormer-B3 mask-only | 51.88 | 47,225,796 |
| Total, sequential | 63.19 | 56,654,749 |

## D. SegFormer-B2 mask only, validation comparison

512 px, CRACK500 images over 1024 px tiled to native 512, segmentation loss only, 40 epochs. Per-GPU batch 2, accumulation 8, effective batch 16. Validation RCD Dice, n=209. This comparison is the validation result. The test was scored once afterwards and was not used to choose the model.

| Model | Dice per image | Dice pooled |
|---|---:|---:|
| Step 3 SegFormer-B2, three seeds | 74.42 ± 1.14 | 85.12 ± 0.65 |
| Step 9 S3, joint loss, seed 42, epoch 25, threshold 0.55 | 74.81 | 85.05 |
| B2 mask-only, three seeds | 80.15 ± 0.35 | 88.91 ± 0.30 |

The three mask-only seeds: epoch 39 / 38 / 40, thresholds 0.45 / 0.50 / 0.45, Dice per image 80.47 / 80.19 / 79.78.

Test, RCD n=266, scored once:

| Model | Dice per image | Dice pooled | IoU per image | IoU pooled |
|---|---:|---:|---:|---:|
| Step 3 SegFormer-B2 | 73.60 ± 0.69 | 82.53 ± 0.78 | 61.43 ± 0.93 | 70.27 ± 1.13 |
| B2 mask-only | 78.54 ± 0.08 | 87.08 ± 0.29 | 67.86 ± 0.07 | 77.12 ± 0.45 |

## E. SegFormer-B3 mask only, protocol split, seed 42

Fresh training. Per-GPU batch 1, accumulation 16, effective batch 16. Best epoch 40. Threshold 0.55, chosen on validation. Held-out RCD real masks, n=688. The all-rows score uses 4,465 RCD real masks inside the 10,000 protocol rows, including training rows. Published segmentation: precision 91.5, recall 90.7, Dice 94.7, IoU 92.3. Published type and mask: precision 94.8, recall 94.2, F1 94.5, Dice 94.7, IoU 92.3. Those published Dice and IoU are single reported values.

| Rows | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| Held-out RCD, per image | 86.32 | 90.34 | 87.85 | 79.49 |
| Held-out RCD, pooled | 92.55 | 93.32 | 92.93 | 86.80 |
| All 10,000 rows, RCD real masks, per image | 86.46 | 90.79 | 88.16 | 80.00 |
| All 10,000 rows, RCD real masks, pooled | 92.91 | 94.19 | 93.54 | 87.87 |

## Step 12 (appended)

Step 12 is complete. GPU 0 ran the protocol SegFormer-B2 mask-only queue. GPU 1 ran the CRACK500 checks, the latency measurement, and the CRACK500-only model. The final system was chosen on v3 validation only. Test scores were not used to choose it. The v3 split is `split_manifests_grouped_v3`, seed 776. The protocol split is `split_manifests_mdpi_protocol`, seed 42.

## A. Final system, chosen on validation

YOLO11-s for crack type and boxes. SegFormer-B2 mask-only for masks. Validation RCD Dice, n=209, seeds 42, 1, and 2: B2 mask-only mean 80.15 (80.47 / 80.19 / 79.78). B3 mask-only mean 79.78 (79.67 / 79.73 / 79.95). The saved YOLO file predicts at confidence 0.001 and keeps the highest box. SegFormer type is used only when YOLO returns no box. That happened for 0 of 563 v3 test images, for seeds 42, 1, and 2.

Phase A pooled-box head regresses one averaged box; not a RetinaNet. Note row only.

Group bootstrap, 1,000 draws, seed 42, 266 images in 54 groups. Per-image Dice:

| Comparison | Difference | 95% interval |
|---|---:|---|
| B2 mask-only minus Step 3 SegFormer-B2 | +4.94 | 3.48 to 6.84 |
| B2 mask-only minus Phase A | +14.33 | 9.75 to 20.00 |
| B3 mask-only minus B2 mask-only | −0.05 | −1.04 to 0.83 |

The B3 minus B2 interval includes 0. Pooled Dice has a point difference only, because the saved files store one Dice per image and not the pixel counts: B2 minus Step 3 is +4.55, B2 minus Phase A is +13.25, and B3 minus B2 is +0.20.

## B. CRACK500 overlap

Six original-photo names appear in train or val and in test. A 64-bit DCT perceptual hash compared every train or val image of that name with every test crop. The same photo would need a Hamming distance of 6 or less. The closest distances are 22, 22, 22, 22, 28, and 22. Four crop names under `20160328_154452` occur in both train and test; those files are different pixels.

name match only, no overlap.

Official test crops: 1,124. Clean test crops: 1,124. Of the test crops, 1,105 are 640×360 and 19 are 360×640. Each crop kept its own size. Black padding reached a multiple of 32. The score uses the original pixels. The threshold was chosen on all 348 validation crops.

## C. CRACK500 native rescore, seed 42

The literature-comparable row is all 1,124 official test crops. These models were trained at 512 px and scored here at native size. This is a different evaluation from the Step 11 score of 1,324 images resized to 512 px.

| Model | Threshold | Precision | Recall | F1 / Dice | IoU | ODS F1 | OIS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2 mask-only, per image | 0.71 | 69.08 | 77.64 | 71.04 | 56.89 | 71.06 at 0.67 | 74.53 |
| B2 mask-only, pooled | 0.71 | 71.56 | 77.63 | 74.47 | 59.33 |  |  |
| B3 mask-only, per image | 0.45 | 68.40 | 77.74 | 70.43 | 56.33 | 70.43 at 0.43 | 74.23 |
| B3 mask-only, pooled | 0.45 | 68.63 | 79.81 | 73.80 | 58.48 |  |  |

## D. Latency of the final system, GPU 1

One Quadro RTX 4000. Batch 1, fp32, 100 warm-up images, then 500 timed v3 test images. SegFormer-B2 mask-only is timed at its training size, 512 px. GPU 0 was training the protocol run at the same time. The total is the sum of the two timed means.

| Model | ms per image | Parameters |
|---|---:|---:|
| YOLO11-s, type and boxes | 14.24 | 9,428,953 |
| SegFormer-B2 mask-only | 38.01 | 27,349,956 |
| Total, sequential | 52.26 | 36,778,909 |

## E. CRACK500-only SegFormer-B2, seed 42

Trained on all 1,896 official train crops. The six name-matched photos stayed in training. Validation used all 348 official val crops. Native size, 40 epochs, per-GPU batch 2, accumulation 8, effective batch 16. The checkpoint is the best validation Dice at threshold 0.5: 77.96. The operating threshold 0.52 was then chosen on the same 348 crops. The test was scored once, on all 1,124 official test crops.

| | Threshold | Precision | Recall | F1 / Dice | IoU | ODS F1 | OIS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Per image | 0.52 | 68.65 | 77.20 | 70.41 | 56.25 | 70.42 at 0.47 | 74.16 |
| Pooled | 0.52 | 70.45 | 78.28 | 74.16 | 58.93 |  |  |

## F. SegFormer-B2 mask only, protocol split, seed 42

Fresh training, resumed at epoch 36 after the run stopped during epoch 40. Per-GPU batch 2, accumulation 8, effective batch 16. Best epoch 39. Threshold 0.55, chosen on the 686 validation masks. Validation Dice is 86.18 per image and 92.02 pooled. IoU per image is 77.06. Held-out RCD real masks, n=688. The all-rows score uses 4,465 RCD real masks inside the 10,000 protocol rows. Published segmentation: precision 91.5, recall 90.7, Dice 94.7, IoU 92.3.

| Rows | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| Held-out RCD, per image | 85.68 | 89.25 | 86.87 | 78.11 |
| Held-out RCD, pooled | 91.83 | 92.75 | 92.29 | 85.68 |
| All 10,000 rows, RCD real masks, per image | 85.54 | 89.86 | 87.20 | 78.57 |
| All 10,000 rows, RCD real masks, pooled | 91.90 | 93.51 | 92.70 | 86.39 |

RESULTS FROZEN (v2)

## Step 13. Inference only

No training. Jobs 1 and 3 ran on separate GPUs. The latency job started only after both had finished and both GPUs had no compute process.

Phase A pooled-box head regresses one averaged box; not a RetinaNet. Note row only.

### A. Protocol crack type, YOLO pipeline, seed 42

Checkpoint `results/step5c_mdpi_protocol/yolo_pipeline_seed42/best_map50.pt`. The score uses the highest-confidence YOLO box at confidence 0.001. The SegFormer-B2 protocol prediction is used only when YOLO returns no box. That fallback was 0 of 1,500 validation rows and 0 of 10,000 rows. The held-out test was not scored again.

Stored SegFormer-B2 protocol validation macro F1: 95.06 (`results/step5c_mdpi_protocol/segformer_b2_seed42/results/validation_summary.json`, raw 95.05834191047944). YOLO pipeline validation macro F1: 91.83. The protocol crack-type model is SegFormer-B2. The v3 clean choice remains YOLO11-s.

Validation, n=1,500. Accuracy 91.80.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Alligator | 96.15 | 91.01 | 93.51 |
| Longitudinal | 87.97 | 95.41 | 91.54 |
| Transverse | 92.78 | 88.20 | 90.43 |
| Macro | 92.30 | 91.54 | 91.83 |

Confusion, rows true and columns predicted, order alligator, longitudinal, transverse: 425, 25, 17; 11, 541, 15; 6, 49, 411.

All 10,000 rows. Accuracy 92.75.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Alligator | 96.61 | 94.53 | 95.56 |
| Longitudinal | 88.43 | 95.33 | 91.75 |
| Transverse | 94.31 | 88.06 | 91.08 |
| Macro | 93.12 | 92.64 | 92.80 |

Confusion, same order: 3025, 120, 55; 53, 3432, 115; 53, 329, 2818.

### B. CRACK500 definitions, all 1,124 official test crops, seed 42

Pixel tolerance 0. Threshold grid 0.01 to 0.99, step 0.01. Per-image F1 is the mean of each image's F1 at the validation threshold. Pooled F1 uses the summed true positives, false positives, and false negatives. ODS is the one dataset threshold that maximizes pooled F1. OIS is the best threshold on each image, then the mean. An empty image has per-image F1 1.0 when true positives, false positives, and false negatives are all zero.

The Step 12 ODS maximized mean per-image F1 (B2 71.06 at 0.67; CRACK500-only 70.42 at 0.47). Those numbers stay. The ODS below is the pooled definition. Per-image F1 and pooled F1 at the validation threshold match Step 12.

| Model | Threshold | Per-image F1 | Pooled F1 | ODS | OIS |
|---|---:|---:|---:|---:|---:|
| B2 mask-only | 0.71 | 71.04 | 74.47 | 74.48 at 0.69 | 74.53 |
| CRACK500-only B2 | 0.52 | 70.41 | 74.16 | 74.17 at 0.56 | 74.16 |

B2 mask-only pooled counts: TP 11,238,936, FP 4,466,352, FN 3,238,432. Checkpoint `results/step11/segformer_b2_maskonly/seed42/models/segformer_b2_maskonly_best.pt`.

CRACK500-only pooled counts: TP 11,332,393, FP 4,752,316, FN 3,144,975. Checkpoint `results/step12/crack500_only_b2_seed42/models/segformer_b2_crack500_only_best.pt`.

### C. Latency, both GPUs idle

One Quadro RTX 4000, CUDA device 0. The other GPU had no compute process. Batch 1, fp32, 100 warm-up images, then 500 timed v3 test images. YOLO11-s at 640 px. SegFormer-B2 mask-only at 512 px. Phase A is one forward pass at 224 px. The total is the sum of the two timed means.

| Model | ms per image | Parameters |
|---|---:|---:|
| YOLO11-s, type and boxes | 14.12 | 9,428,953 |
| SegFormer-B2 mask-only | 37.43 | 27,349,956 |
| Total, sequential | 51.55 | 36,778,909 |
| Phase A, one forward | 18.49 | 58,721,677 |

The Step 12 timing, GPU 1 while GPU 0 was training, stays 14.24 ms, 38.01 ms, and 52.26 ms.

RESULTS FROZEN (FINAL)

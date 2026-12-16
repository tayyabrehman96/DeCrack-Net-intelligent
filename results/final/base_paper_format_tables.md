# Our results in the base paper's table format (Tables 7, 8, 9, 11, 12)

Base paper: Ashraf et al., Constr. Mater. 2024. Their per-class Tables 7, 8, 9 describe the model WITHOUT transformer; their final model (with transformer) is reported only as averages (Tables 10, 12), plus a confusion matrix for classification (Fig. 5, 10,000 rows, recomputed here).
Ours, clean = v3 leak-free split, test scored once, mean of 3 seeds. Ours, protocol = base paper's protocol rebuilt (leaky row split), seed 42.
Final system: YOLO11-s (crack type and boxes) + SegFormer-B2 mask-only (masks). Base method rebuilt = Phase A (classification, masks) and RetinaNet ResNet-50-FPN COCO (detection).
All values in percent; per-class values are means over seeds, std in the Average column where available.

## Table 7 format. Detection (RDD for clean rows)

| Metric | Model / setting | Alligator | Longitudinal | Transverse | Average |
|---|---|---:|---:|---:|---:|
| Precision | Base paper, no transformer (Table 7) | 88.4 | 90.2 | 87.6 | 88.7 |
| | Base paper, final (Table 12) | – | – | – | 94.3 |
| | Ours, protocol, all 10,000 rows | – | – | – | 94.2 |
| | Base method rebuilt, clean (RetinaNet) | 47.8 | 46.8 | 41.8 | 45.8 ± 1.5 |
| | **Ours, clean (YOLO11-s)** | **49.8** | **47.9** | **47.2** | **48.1 ± 1.7** |
| Recall | Base paper, no transformer | 86.7 | 88.5 | 85.9 | 87.0 |
| | Base paper, final | – | – | – | 95.1 |
| | Ours, protocol, all 10,000 rows | – | – | – | 92.7 |
| | Base method rebuilt, clean | 49.4 | 39.2 | 31.7 | 39.4 ± 0.5 |
| | **Ours, clean** | **49.9** | **41.8** | **45.1** | **44.3 ± 2.5** |
| F1 | Base paper, no transformer | 87.5 | 89.3 | 86.7 | 87.8 |
| | Base paper, final | – | – | – | 94.4 |
| | Ours, protocol, all 10,000 rows | – | – | – | 93.4 |
| | Base method rebuilt, clean | 48.4 | 42.6 | 36.0 | 42.3 ± 0.5 |
| | **Ours, clean** | **49.8** | **44.6** | **46.1** | **46.1 ± 0.5** |
| IoU (matched boxes) | Base paper, no transformer | 78.8 | 80.5 | 77.1 | 78.8 |
| | Base paper, final | – | – | – | 93.2 |
| | Ours, protocol, all 10,000 rows | – | – | – | 89.5 |
| | Base method rebuilt, clean | 73.5 | 73.1 | 71.1 | 72.8 ± 0.3 |
| | **Ours, clean** | **74.0** | **73.6** | **72.3** | **73.4 ± 0.8** |
| mAP / AP at 0.5 | Base paper, no transformer | 88 | 90 | 87 | 88 |
| | Ours, protocol, all 10,000 rows | – | – | – | 95.5 |
| | Base method rebuilt, clean | 45.0 | 33.6 | 24.5 | 34.4 ± 0.5 |
| | **Ours, clean** | **45.2** | **39.5** | **38.2** | **41.0 ± 1.3** |

Clean detection: IoU ≥ 0.5, one-to-one matching, confidence chosen on validation per seed, RDD test n=297. The base paper does not state its IoU threshold or matching rule.

## Table 8 format. Classification (crack type)

| Metric | Model / setting | Alligator | Longitudinal | Transverse | Average |
|---|---|---:|---:|---:|---:|
| Precision | Base paper, no transformer (Table 8) | 87.9 | 89.8 | 87.1 | 88.3 |
| | Base paper, final, from Fig. 5 (all 10,000 rows) | 89.3 | 95.3 | 99.2 | 94.6 (Table 12: 94.8) |
| | Base method rebuilt, protocol, all 10,000 rows | 88.4 | 86.6 | 89.2 | 88.1 |
| | Ours (SegFormer-B2), protocol, all 10,000 rows | 96.3 | 95.5 | 97.1 | 96.3 |
| | Ours (YOLO pipeline), protocol, validation 1,500 | 96.15 | 87.97 | 92.78 | 92.30 |
| | Ours (YOLO pipeline), protocol, all 10,000 rows | 96.61 | 88.43 | 94.31 | 93.12 |
| | Base method rebuilt, clean | 83.0 | 69.9 | 33.1 | 62.0 |
| | **Ours, clean (YOLO pipeline)** | **89.7** | **80.7** | **72.1** | **80.8 ± 1.0** |
| Recall | Base paper, no transformer | 86.4 | 88.3 | 85.7 | 86.8 |
| | Base paper, final, from Fig. 5 | 94.8 | 94.2 | 94.5 | 94.5 (Table 12: 94.2) |
| | Base method rebuilt, protocol, all 10,000 rows | 88.1 | 84.5 | 92.0 | 88.2 |
| | Ours (SegFormer-B2), protocol, all 10,000 rows | 98.5 | 95.3 | 95.2 | 96.3 |
| | Ours (YOLO pipeline), protocol, validation 1,500 | 91.01 | 95.41 | 88.20 | 91.54 |
| | Ours (YOLO pipeline), protocol, all 10,000 rows | 94.53 | 95.33 | 88.06 | 92.64 |
| | Base method rebuilt, clean | 70.6 | 69.9 | 46.1 | 62.2 |
| | **Ours, clean** | **82.7** | **85.9** | **74.5** | **81.0 ± 1.0** |
| F1 | Base paper, no transformer | 87.1 | 89.0 | 86.4 | 87.5 |
| | Base paper, final, from Fig. 5 | 92.0 | 94.8 | 96.8 | 94.5 |
| | Base method rebuilt, protocol, all 10,000 rows | 88.2 | 85.5 | 90.6 | 88.1 |
| | Ours (SegFormer-B2), protocol, all 10,000 rows | 97.4 | 95.4 | 96.1 | 96.3 |
| | Ours (SegFormer-B2), protocol, held-out 1,500 | 95.9 | 93.2 | 94.5 | 94.5 |
| | Ours (YOLO pipeline), protocol, held-out 1,500 | 94.1 | 91.2 | 90.6 | 92.0 |
| | Ours (YOLO pipeline), protocol, validation 1,500 | 93.51 | 91.54 | 90.43 | 91.83 |
| | Ours (YOLO pipeline), protocol, all 10,000 rows | 95.56 | 91.75 | 91.08 | 92.80 |
| | Base method rebuilt, clean | 76.3 | 69.9 | 38.5 | 61.6 |
| | **Ours, clean** | **86.1** | **83.2** | **73.3** | **80.9 ± 1.0** |
| Accuracy | Base paper, final, from Fig. 5 | – | – | – | 94.5 |
| | Ours (SegFormer-B2), protocol, all 10,000 rows | – | – | – | 96.3 |
| | Ours (YOLO pipeline), protocol, validation 1,500 | – | – | – | 91.80 |
| | Ours (YOLO pipeline), protocol, all 10,000 rows | – | – | – | 92.75 |
| | Base method rebuilt, clean | – | – | – | 66.4 |
| | **Ours, clean** | – | – | – | **82.8 ± 0.8** |

Note: the base paper's Table 8 "Classification Accuracy" row equals its Table 7 detection precision row; it is not reproduced here.

On the protocol split the crack-type model is SegFormer-B2. Its stored validation macro F1 is 95.06, against 91.83 for the YOLO pipeline on the same 1,500 validation rows. The held-out test was not scored again for that choice. The v3 clean choice stays the YOLO pipeline. Phase A pooled-box head regresses one averaged box; not a RetinaNet. Note row only.

## Table 9 format. Segmentation (RCD real masks; per-class = images of that crack type)

| Metric | Model / setting | Alligator | Longitudinal | Transverse | Average |
|---|---|---:|---:|---:|---:|
| Dice | Base paper, no transformer (Table 9) | 80.5 | 82.0 | 78.5 | 80.3 |
| | Base paper, final (Table 12) | – | – | – | 94.7 |
| | Ours, protocol, held-out, per image / pooled | – | – | – | 86.9 / 92.3 |
| | Base method rebuilt, clean, per image | 69.1 | 55.4 | 69.8 | 64.2 |
| | **Ours, clean, per image** | **81.4** | **73.8** | **80.8** | **78.5 ± 0.1** |
| | **Ours, clean, pooled** | – | – | – | **87.1 ± 0.3** |
| IoU | Base paper, no transformer | 74.2 | 76.0 | 72.5 | 74.2 |
| | Base paper, final | – | – | – | 92.3 |
| | Ours, protocol, held-out, per image / pooled | – | – | – | 78.1 / 85.7 |
| | Base method rebuilt, clean, per image | 57.4 | 42.0 | 55.5 | 51.6 |
| | **Ours, clean, per image** | **72.3** | **61.2** | **68.6** | **67.9 ± 0.1** |
| | **Ours, clean, pooled** | – | – | – | **77.1 ± 0.5** |
| Precision | Base paper, no transformer | 84.5 | 85.7 | 82.6 | 84.3 |
| | Base paper, final | – | – | – | 91.5 |
| | Ours, protocol, held-out, per image / pooled | – | – | – | 85.7 / 91.8 |
| | Base method rebuilt, clean, per image | – | – | – | 67.3 |
| | **Ours, clean, per image / pooled** | – | – | – | **81.5 / 88.6** |
| Recall | Base paper, no transformer | 83.0 | 84.3 | 81.2 | 82.8 |
| | Base paper, final | – | – | – | 90.7 |
| | Ours, protocol, held-out, per image / pooled | – | – | – | 89.3 / 92.8 |
| | Base method rebuilt, clean, per image | – | – | – | 72.6 |
| | **Ours, clean, per image / pooled** | – | – | – | **81.3 / 85.7** |

Clean test: 266 masks (alligator 139, longitudinal 97, transverse 30). The base paper's final Dice 94.7 and IoU 92.3 exceed the ceiling implied by its own precision 91.5 and recall 90.7 (Dice ≤ 91.1, IoU ≤ about 83.7). Pixel accuracy is not reported here.

## Table 11 format. Inference time

| Metric | Base paper, without transformer | Base paper, with transformer | Ours (final system) |
|---|---:|---:|---:|
| Detection time (ms) | 45 | 58 | 14.1 (YOLO11-s: boxes and crack type together) |
| Classification time (ms) | 35 | 43 | included above |
| Segmentation time (ms) | 30 | 34 | 37.4 (SegFormer-B2 mask-only) |
| Total inference time (ms) | 110 | 135 | **51.5** |
| Parameters | not reported | not reported | 36.8 M (9.4 M + 27.3 M) |
| GPU | RTX 3090 | RTX 3090 | Quadro RTX 4000, idle |

Ours: batch 1, fp32, 100 warm-up then 500 timed v3 test images, CUDA device 0, the other GPU idle. SegFormer-B2 mask-only is timed at 512 px. Raw means are 14.12 ms, 37.43 ms, and 51.55 ms. Phase A, one forward at 224 px, is 18.49 ms and 58,721,677 parameters. Phase A pooled-box head regresses one averaged box; not a RetinaNet. The earlier timing, GPU 1 while GPU 0 was training, was 14.24 ms, 38.01 ms, and 52.26 ms. The base paper does not describe its timing setup.

## Table 12 format. Overall summary

| Task | Model / setting | Precision | Recall | F1 | IoU | Dice |
|---|---|---:|---:|---:|---:|---:|
| Detection | Base paper (published) | 94.3 | 95.1 | 94.4 | 93.2 | – |
| | Ours, protocol, all 10,000 rows | 94.2 | 92.7 | 93.4 | 89.5 | – |
| | Base method rebuilt, clean | 45.8 | 39.4 | 42.3 | 72.8 | – |
| | **Ours, clean** | **48.1** | **44.3** | **46.1** | **73.4** | – |
| Classification | Base paper (published) | 94.8 | 94.2 | 94.5 | – | – |
| | Ours (SegFormer-B2), protocol, held-out / all 10,000 | 94.6 / 96.3 | 94.5 / 96.3 | 94.5 / 96.3 | – | – |
| | Ours (YOLO pipeline), protocol, held-out | 92.3 | 91.8 | 92.0 | – | – |
| | Ours (YOLO pipeline), protocol, validation 1,500 | 92.3 | 91.5 | 91.8 | – | – |
| | Ours (YOLO pipeline), protocol, all 10,000 | 93.1 | 92.6 | 92.8 | – | – |
| | Base method rebuilt, clean | 62.0 | 62.2 | 61.6 | – | – |
| | **Ours, clean** | **80.8** | **81.0** | **80.9** | – | – |
| Segmentation | Base paper (published) | 91.5 | 90.7 | – | 92.3 | 94.7 |
| | Ours, protocol, held-out, pooled | 91.8 | 92.8 | – | 85.7 | 92.3 |
| | Base method rebuilt, clean, per image | 67.3 | 72.6 | – | 51.6 | 64.2 |
| | **Ours, clean, per image / pooled** | **81.5 / 88.6** | **81.3 / 85.7** | – | **67.9 / 77.1** | **78.5 / 87.1** |

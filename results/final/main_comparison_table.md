# Main comparison: base paper, base method rebuilt, our architecture

Source: frozen results (RESULTS FROZEN (FINAL)), final_numbers.json, base_paper_format_tables.md, table12_comparison.md.
- Base paper (published): Ashraf et al., Constr. Mater. 2024, Table 12 (with transformer); Fig. 5 for per-class crack type; Table 11 for time.
- Base method rebuilt: the base paper's architecture trained by us. Phase A (ResNet-50 + FPN + ViT, ResNet-34 class branch, U-Net) for crack type and masks; RetinaNet ResNet-50-FPN (COCO) for detection.
- Our architecture: YOLO11-s (crack type and boxes) + SegFormer-B2 trained for masks only. On the base paper's protocol, the crack-type model chosen on that protocol's validation set is SegFormer-B2.
- Their protocol: images augmented to 10,000 rows, then a random row split; 1,232 of 1,500 test rows share a source image with training. One seed.
- Clean split: our leak-free grouped split (v3, seed 776); test scored once; ours = mean ± std over 3 seeds.
- Segmentation: pooled value first, per-image value in brackets. Percentages; higher is better except time.

| Task | Metric | Base paper (published) | Base method rebuilt, their protocol | **Our architecture, their protocol** | Base method rebuilt, clean split | **Our architecture, clean split** | Gain on clean split (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| Crack type | Precision | 94.8 | 85.1 | **94.6** | 62.0 | **80.8 ± 1.0** | +18.8 |
| | Recall | 94.2 | 85.4 | **94.5** | 62.2 | **81.0 ± 1.0** | +18.8 |
| | F1 | 94.5 | 85.2 | **94.5** | 61.6 | **80.9 ± 1.0** | **+19.3** (+12.9 to +25.8) |
| | F1, all 10,000 rows (their Fig. 5 set) | 94.5 | 88.1 | **96.3** | – | – | – |
| | Accuracy, test | not reported in Table 12 | 85.1 | **94.5** | 66.4 | **82.8 ± 0.8** | **+16.3** (+11.7 to +21.3) |
| | Accuracy, all 10,000 rows (their Fig. 5 set) | 94.5 | 88.0 | **96.3** | – | – | – |
| | Per-class accuracy, alligator / longitudinal / transverse | 94.8 / 94.2 / 94.5 (Fig. 5) | 88.1 / 84.5 / 92.0 (all rows) | **98.5 / 95.3 / 95.2** (all rows) | 70.6 / 69.9 / 46.1 | **82.7 / 85.9 / 74.5** | +12.1 / +16.0 / +28.4 |
| | Transverse F1 (hardest class) | 96.8 | 86.9 | **94.5** | 38.5 | **73.3 ± 2.4** | **+34.8** |
| Detection | Precision | 94.3 | not run | **94.2** | 45.8 | **48.1 ± 1.7** | +2.3 |
| | Recall | 95.1 | not run | 92.7 | 39.4 | **44.3 ± 2.5** | +4.9 |
| | F1 | 94.4 | not run | 93.4 | 42.3 | **46.1 ± 0.5** | **+3.7** (+1.0 to +6.4) |
| | IoU (matched boxes) | 93.2 | not run | 89.5 | 72.8 | **73.4 ± 0.8** | +0.6 |
| | mAP at 0.5 | – | not run | **95.5** | 34.4 | **41.0 ± 1.3** | **+6.6** (+3.3 to +10.0) |
| Segmentation | Precision | 91.5 | 80.1 (69.3) | **91.8 (85.7)** | 78.9 (67.3) | **88.6 (81.5)** | +9.7 (+14.2) |
| | Recall | 90.7 | 61.9 (70.3) | **92.8 (89.3)** | 69.4 (72.6) | **85.7 (81.3)** | +16.3 (+8.7) |
| | Dice | 94.7 | 69.9 (65.0) | 92.3 (86.9) | 73.8 (64.2) | **87.1 (78.5)** | **+13.3 (+14.3, CI +9.8 to +20.0)** |
| | IoU | 92.3 | 53.7 (51.8) | 85.7 (78.1) | 58.5 (51.6) | **77.1 (67.9)** | +18.6 (+16.3) |
| Speed and size | Time per image (ms), batch 1 | 135 (RTX 3090) | 18.5 | 51.6 | 18.5 | 51.6 | +33.1 ms (slower) |
| | Parameters (M) | not reported | 58.7 | **36.8** | 58.7 | **36.8** | −21.9 M (smaller) |

Notes:
- Accuracy: overall share of images with the correct crack type. Per-class accuracy is the share of each crack type classified correctly (per-class recall). The base paper reports no accuracy for its final model in Table 12; 94.5 is recomputed from its Fig. 5 confusion matrix (10,000 rows). Held-out protocol accuracy, n=1,500, new largest-area label, seed 42: Phase A 85.1, SegFormer-B2 94.5. Per-class accuracy is recall: Phase A 86.0 / 80.9 / 89.2, SegFormer-B2 97.4 / 93.2 / 92.8. Clean-split accuracy interval: 1,000-draw group bootstrap, 351 groups, seeds paired.
- Segmentation pixel accuracy is not reported: about 85% of RCD pixels are background, so a model that predicts no crack at all already scores about 85%. The base paper gives pixel accuracy only for its model without transformer (Table 9, 86.8).
- Their protocol, detection: our row is the YOLO pipeline detector on all 10,000 rows (RCD + RDD), as in the base paper's Fig. 5 evaluation set; on the 1,500 held-out rows it is P 90.1, R 88.5, F1 89.3, IoU 88.4, mAP 91.9. The base detector (RetinaNet) was not trained on their protocol. The Phase A rebuild head regresses one averaged box; it is not a RetinaNet and is not used for detection.
- Their protocol, crack type: per-row values are held-out 1,500 rows, except the "all 10,000 rows" line.
- The base paper's segmentation Dice 94.7 and IoU 92.3 exceed the ceiling implied by its own precision 91.5 and recall 90.7 (Dice ≤ 91.1, IoU ≤ about 83.7).
- Time: base method rebuilt and ours measured on the same idle Quadro RTX 4000 (batch 1, fp32, 500 images). The base paper's 135 ms is on an RTX 3090 with an unstated setup.
- Gains without an interval are point differences; intervals are 1,000-draw group bootstraps on the clean test set.

# Step 9 comparison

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

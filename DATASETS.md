# Datasets

The images are not in this repository. Download them from the publishers and keep their licences.

| Dataset | Use in this work | Official source |
|---|---|---|
| RCD-IIUM | Typed polygons: alligator, longitudinal, transverse | [GitHub](https://github.com/ArselanAshraf/RCD-IIUM-Road-Crack-Detection-Dataset-) |
| RDD2022 | Boxes. D00 longitudinal, D10 transverse, D20 alligator. D40 potholes are left out. The journal cap is 2,000 images. | [Kaggle](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022) |
| CRACK500 | Binary masks for the external segmentation check. 1,124 test images. No crack-type labels. | [Kaggle](https://www.kaggle.com/datasets/pauldavid22/crack50020220509t090436z001) |

The grouped split used for model choice is seed 776. The file lists are in `results/split_manifests_grouped_v3/`. An image is assigned by its source id, so augmented copies of one photograph stay in one partition.

Place a local copy like this:

```text
code/data/rcd_iium/
code/data/rdd_2022/
code/data/crack_500/
```

`code/data_loader.py` reads those folders.

# Data

Training expects `data/heart_disease.csv`. It is not committed to the repo.

**Source:** "Heart Disease" by oktayrdeki on Kaggle,
https://www.kaggle.com/datasets/oktayrdeki/heart-disease (10,000 rows, 21 columns,
20% positive). Check the licence on that page before you redistribute the file.

```bash
# with the Kaggle CLI (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d oktayrdeki/heart-disease -p data --unzip
```

The original project read an `.xlsx` export of the same file. `training/train.py`
accepts either format: `python -m training.train --data path/to/file.xlsx`.

To check that you have the same file the published model was trained on:

```bash
sha256sum data/heart_disease.csv
# 976a5729633b503a782a8778812fd0c2114f9e35bb2c798ba5efa6477e4efdab
```

`reports/metrics.json` records the hash of the file each run used.

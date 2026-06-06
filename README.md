# DM2026 Assignment 3 - Human Activity Recognition

This repository contains my code and dataset for Data Mining 2026 Assignment 3: Human Activity Recognition using accelerometer readings.

## Final Model

The final selected model is:

**Fusion tab64 CV ensemble**

The model combines:

* A 1D ResNet sequence branch using the six raw sequential channels:

  * `mean_x`
  * `mean_y`
  * `mean_z`
  * `std_x`
  * `std_y`
  * `std_z`
* A handcrafted feature MLP branch using global statistical features:

  * summary statistics
  * magnitude-based features
  * first-order difference statistics
  * signal magnitude area
  * axis correlations
* 5-fold GroupKFold cross-validation
* 3-seed ensemble: `[42, 123, 2026]`

The final public leaderboard score was **0.8183**.

## Repository Structure

```text
DM2026-Assignment-3/
│
├── README.md
├── requirements.txt
├── train_resnet1d_fusion_3seed.py
├── sample_submission.csv
│
├── train/
│   └── train/
│       ├── User_001/
│       ├── User_002/
│       └── ...
│
└── test/
    └── test/
        ├── User_061/
        ├── User_062/
        └── ...
```

## Files

| File                                       | Description                                                                                      |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| `train_resnet1d_fusion_3seed.py`           | Final model code. Trains the Fusion tab64 3-seed CV ensemble and generates the final submission. |
| `requirements.txt`                         | Required Python packages.                                                                        |
| `sample_submission.csv`                    | Kaggle submission template.                                                                      |

## Dataset

The dataset is included in this repository.

The training and test files follow the official Kaggle folder structure:

```text
train/train/User_xxx/*.csv
test/test/User_xxx/*.csv
sample_submission.csv
```

Each CSV file represents one 5-minute activity segment. The activity label is assigned to the entire sequence rather than to each individual time step.

## Environment

The code was developed using Python and PyTorch.

Install the required packages:

```bash
pip install -r requirements.txt
```

The required packages are:

```text
numpy
pandas
scipy
scikit-learn
torch
```

## How to Run

Run the final model with:

```bash
python train_resnet1d_fusion_3seed.py
```

The script will:

1. Load training and test CSV files.
2. Sort each CSV file by the `index` column.
3. Extract the six-channel sequential input.
4. Extract handcrafted statistical features.
5. Normalize sequence and handcrafted features using training statistics.
6. Train a 3-seed, 5-fold GroupKFold CV ensemble.
7. Generate prediction probabilities and the final submission file.

## Output Files

After running the final script, the following files will be generated:

```text
submission_resnet1d_fusion_tab64_3seed.csv
submission_resnet1d_fusion_tab64_3seed_prob.csv
oof_prob_resnet1d_fusion_tab64_3seed.csv
```

The Kaggle submission file is:

```text
submission_resnet1d_fusion_tab64_3seed.csv
```

## Reproducibility

The final model uses three random seeds:

```text
42, 123, 2026
```

The training split is based on `GroupKFold`, where the user folder name is used as the group ID. This prevents samples from the same user from being split into both training and validation folds.

## Notes

The final selected model is implemented in:

```text
train_resnet1d_fusion_3seed.py
```

The script:

```text
train_resnet1d_fusion_tab64_full3seed.py
```

was used only for the full-data retraining ablation experiment and was not selected as the final model.

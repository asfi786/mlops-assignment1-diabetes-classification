# Assignment 1: Diabetes Classification Using Scikit-learn, Git and DVC

## Objective
Classify diabetes using the provided synthetic diabetes dataset, track dataset versions and trained models with DVC, and maintain the project with Git/GitHub.

## Dataset
- File: `data/raw/synthetic_diabetes.csv`
- Rows: 5,000
- Columns: 16 (15 features + `diabetes` target)
- Target distribution: class 1 = 3,230, class 0 = 1,770
- Missing values: none

## Workflow
1. Load the raw dataset from `data/raw/synthetic_diabetes.csv`.
2. Split the data into 80% training and 20% testing sets using stratified sampling (`random_state=42`).
3. Fit Min-Max scaling on the training features only and apply the same scaler to the test set.
4. Apply SMOTE to the scaled training set only so the test set remains original and untouched.
5. Train three Scikit-learn classifiers on the SMOTE-balanced training set.
6. Evaluate every model on the untouched test set using Accuracy, Precision and Recall.
7. Save processed datasets and trained models, then track them with DVC.

## Preprocessing Results
- Training set before SMOTE: 4,000 rows (class 0 = 1,416, class 1 = 2,584)
- Test set: 1,000 rows (class 0 = 354, class 1 = 646)
- Training set after SMOTE: 5,168 rows (class 0 = 2,584, class 1 = 2,584)
- Processed files:
  - `data/processed/train_scaled.csv`
  - `data/processed/test_scaled.csv`
  - `data/processed/train_smote.csv`
  - `data/processed/minmax_scaler.joblib`

## Models
- Logistic Regression
- Random Forest
- Support Vector Machine

## Model Evaluation Results

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Random Forest | 1.000 | 1.000 | 1.000 |
| Logistic Regression | 0.960 | 0.986 | 0.952 |
| Support Vector Machine | 0.958 | 0.981 | 0.954 |

Random Forest performed best on the untouched test set. The synthetic dataset appears highly separable, which explains the very strong scores.

## Project Structure
```text
.
├── data/
│   ├── raw/synthetic_diabetes.csv
│   └── processed/
├── models/
├── notebooks/diabetes_classification.ipynb
├── reports/model_comparison.csv
├── src/preprocess.py
├── src/train_models.py
├── README.md
└── requirements.txt
```

## How to Run
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train_models.py
```

## DVC Tracking
Processed datasets and trained models are tracked with DVC. Evidence of successful DVC tracking is saved in `reports/dvc_evidence.txt` and `reports/dvc_terminal_screenshot.png`, and the generated `.dvc` files are committed to Git.

![DVC tracking evidence](reports/dvc_terminal_screenshot.png)

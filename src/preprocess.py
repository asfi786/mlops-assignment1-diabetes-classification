"""Preprocessing for Assignment 1: stratified split, Min-Max scaling, SMOTE (train only)."""
from pathlib import Path
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "synthetic_diabetes.csv"
OUT = ROOT / "data" / "processed"
TARGET = "diabetes"
RANDOM_STATE = 42

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    train_scaled = X_train_scaled.copy(); train_scaled[TARGET] = y_train.values
    test_scaled = X_test_scaled.copy(); test_scaled[TARGET] = y_test.values
    train_scaled.to_csv(OUT / "train_scaled.csv", index=False)
    test_scaled.to_csv(OUT / "test_scaled.csv", index=False)
    joblib.dump(scaler, OUT / "minmax_scaler.joblib")

    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    train_smote = pd.DataFrame(X_res, columns=X.columns); train_smote[TARGET] = y_res
    train_smote.to_csv(OUT / "train_smote.csv", index=False)

    print(f"Raw shape: {df.shape}")
    print(f"Train shape: {train_scaled.shape}, class counts: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test shape: {test_scaled.shape}, class counts: {y_test.value_counts().sort_index().to_dict()}")
    print(f"SMOTE train shape: {train_smote.shape}, class counts: {pd.Series(y_res).value_counts().sort_index().to_dict()}")

if __name__ == "__main__":
    main()

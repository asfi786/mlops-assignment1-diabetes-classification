"""Train three classifiers on the SMOTE-balanced training set and evaluate on the untouched test set."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
TARGET = "diabetes"
RANDOM_STATE = 42

def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROCESSED / "train_smote.csv")
    test = pd.read_csv(PROCESSED / "test_scaled.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Support Vector Machine": SVC(random_state=RANDOM_STATE),
    }
    rows, details = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
        })
        details[name] = {
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        joblib.dump(model, MODELS / (name.lower().replace(" ", "_") + ".joblib"))
        print(name, rows[-1])

    comparison = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    (REPORTS / "evaluation_details.json").write_text(json.dumps(details, indent=2))
    print(comparison.to_string(index=False))

if __name__ == "__main__":
    main()

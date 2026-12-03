from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATASET_PATH = Path("Telco-Customer-Churn.csv")
ALTERNATE_DATASET_PATH = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = Path("churn_model.pkl")
ENCODERS_PATH = Path("encoders.pkl")

FEATURE_COLUMNS = [
    "tenure",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "MonthlyCharges",
    "PaperlessBilling",
    "PaymentMethod",
]
CATEGORICAL_COLUMNS = [
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
TARGET_COLUMN = "Churn"


def main():
    dataset_path = (
        DATASET_PATH
        if DATASET_PATH.is_file()
        else ALTERNATE_DATASET_PATH
        if ALTERNATE_DATASET_PATH.is_file()
        else None
    )
    if dataset_path is None:
        raise FileNotFoundError(
            f"Could not find {DATASET_PATH} or {ALTERNATE_DATASET_PATH}. Place the "
            "Telco Customer Churn CSV in the project root and run this script again."
        )

    data = pd.read_csv(dataset_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )

    data = data[required_columns].dropna().copy()
    encoders = {}

    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        data[column] = encoder.fit_transform(data[column].astype(str))
        encoders[column] = encoder

    data[TARGET_COLUMN] = data[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    data = data.dropna(subset=[TARGET_COLUMN])

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved encoders to {ENCODERS_PATH}")


if __name__ == "__main__":
    main()

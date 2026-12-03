from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)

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

if not MODEL_PATH.is_file() or not ENCODERS_PATH.is_file():
    raise FileNotFoundError(
        "Model artifacts are missing. Run `python train_model.py` first to create "
        "churn_model.pkl and encoders.pkl."
    )

model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODERS_PATH)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    form_values = {
        "tenure": request.form["tenure"],
        "StreamingTV": request.form["StreamingTV"],
        "StreamingMovies": request.form["StreamingMovies"],
        "Contract": request.form["Contract"],
        "MonthlyCharges": request.form["MonthlyCharges"],
        "PaperlessBilling": request.form["PaperlessBilling"],
        "PaymentMethod": request.form["PaymentMethod"],
    }

    features = {
        "tenure": int(form_values["tenure"]),
        "StreamingTV": form_values["StreamingTV"],
        "StreamingMovies": form_values["StreamingMovies"],
        "Contract": form_values["Contract"],
        "MonthlyCharges": float(form_values["MonthlyCharges"]),
        "PaperlessBilling": form_values["PaperlessBilling"],
        "PaymentMethod": form_values["PaymentMethod"],
    }
    for column in CATEGORICAL_COLUMNS:
        features[column] = int(encoders[column].transform([features[column]])[0])

    input_data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)[0]
    churn_class_index = list(model.classes_).index(1)
    probability = round(float(probabilities[churn_class_index]) * 100, 2)

    if probability < 40:
        risk_level = "Low Risk"
    elif probability < 70:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    result = (
        "Customer may churn" if prediction[0] == 1 else "Customer will stay"
    )
    return render_template(
        "index.html",
        result=result,
        probability=probability,
        risk_level=risk_level,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)

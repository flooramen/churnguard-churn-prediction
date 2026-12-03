# ChurnGuard

ChurnGuard is a Flask web app that estimates customer churn risk for streaming services using a Random Forest classifier trained on the Telco Customer Churn dataset.

## Requirements

- Python 3.9 or newer
- `Telco-Customer-Churn.csv` in the project root

The CSV should be the IBM Telco Customer Churn dataset and contain the `tenure`, `StreamingTV`, `StreamingMovies`, `Contract`, `MonthlyCharges`, `PaperlessBilling`, `PaymentMethod`, and `Churn` columns.

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place `Telco-Customer-Churn.csv` beside `train_model.py` and train the model:

```powershell
python train_model.py
```

Training prints accuracy and a classification report, then creates `churn_model.pkl` and `encoders.pkl` in the project root.

## Run the web app

Start Flask after training:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser and submit the customer details to view a churn prediction, probability, and risk level.

The serialized model and encoders are generated locally by `train_model.py`; do not load pickle/joblib files from untrusted sources.

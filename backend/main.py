import json, os, sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
import shap
from fastapi import FastAPI, HTTPException
from scipy.special import expit
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import check
from src import config as C
from src.preprocess import features

DB_URL = os.environ["DATABASE_URL"]
model = joblib.load(C.MODEL_PATH)
cutoff = json.loads(C.THRESHOLD_PATH.read_text())["high_sensitivity"]
estimator = model.named_steps["model"]
prep = model.named_steps["prep"]
training = pd.read_csv(C.SPLIT_DIR / "train.csv")
background = prep.transform(features(training).iloc[:100])
explainer = shap.LinearExplainer(estimator, background)
transformed_names = prep.get_feature_names_out()
SHAP_LABELS = {
    "age": "Age", "trestbps": "Resting blood pressure", "chol": "Cholesterol",
    "thalch": "Maximum heart rate", "oldpeak": "ST depression (oldpeak)",
    "sex": "Sex", "cp": "Chest pain type", "fbs": "Fasting sugar > 120 mg/dl",
    "restecg": "Resting ECG", "exang": "Angina during exercise",
}


def explain(row, transformed):
    """Return grouped, local SHAP contributions in log-odds space."""
    values = np.asarray(explainer.shap_values(transformed))
    if values.ndim == 3:
        values = values[:, :, 1]
    contributions = {}
    for index, name in enumerate(transformed_names):
        prefix, encoded = name.split("__", 1)
        feature = encoded.split("_", 1)[0] if prefix == "cat" else encoded
        contributions[feature] = contributions.get(feature, 0.0) + float(values[0, index])

    output = []
    for feature, amount in sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)[:5]:
        value = row[feature]
        if pd.isna(value):
            shown_value = "Unknown (imputed)"
        elif value in ("True", "False"):
            shown_value = "Yes" if value == "True" else "No"
        else:
            shown_value = str(value)
        output.append({
            "feature": SHAP_LABELS.get(feature, feature),
            "value": shown_value,
            "direction": "raises" if amount >= 0 else "lowers",
            "shap_log_odds": amount,
        })
    return output


def db():
    return psycopg.connect(DB_URL, row_factory=dict_row)


@asynccontextmanager
async def lifespan(_):
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY, inputs JSONB NOT NULL, score REAL NOT NULL,
            flagged BOOLEAN NOT NULL, created_at TIMESTAMPTZ DEFAULT now())""")
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/api/predict")
def predict(patient: dict):
    try:
        row, notes = check(patient)
    except (ValueError, TypeError) as error:
        raise HTTPException(422, str(error))
    transformed = prep.transform(features(pd.DataFrame([row])))
    score = float(expit(estimator.decision_function(transformed)[0]))
    explanation = explain(row, transformed)
    flagged = score >= cutoff
    with db() as conn:
        conn.execute("INSERT INTO predictions (inputs, score, flagged) VALUES (%s, %s, %s)",
                     (Jsonb(patient), score, flagged))
    return {"score": score, "flagged": flagged, "cutoff": cutoff, "notes": notes,
            "explanation": explanation, "explanation_space": "log-odds"}


@app.get("/api/history")
def history():
    with db() as conn:
        return conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 8").fetchall()


from fastapi.staticfiles import StaticFiles

if Path("static").exists():
    app.mount("/", StaticFiles(directory="static", html=True), name="web")

import json, os, sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import check
from src import config as C
from src.preprocess import features

DB_URL = os.environ["DATABASE_URL"]
model = joblib.load(C.MODEL_PATH)
cutoff = json.loads(C.THRESHOLD_PATH.read_text())["high_sensitivity"]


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
    score = float(model.predict_proba(features(pd.DataFrame([row])))[0, 1])
    flagged = score >= cutoff
    with db() as conn:
        conn.execute("INSERT INTO predictions (inputs, score, flagged) VALUES (%s, %s, %s)",
                     (Jsonb(patient), score, flagged))
    return {"score": score, "flagged": flagged, "cutoff": cutoff, "notes": notes}


@app.get("/api/history")
def history():
    with db() as conn:
        return conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 8").fetchall()


from fastapi.staticfiles import StaticFiles

if Path("static").exists():
    app.mount("/", StaticFiles(directory="static", html=True), name="web")

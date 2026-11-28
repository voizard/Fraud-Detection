#!/usr/bin/env python3
"""FastAPI-Serving fuer das Fraud-Modell (Schritt 10).

Minimalversion: Modell + Feature-Konfiguration werden beim Start geladen, dann
stellt die API einen /predict-Endpunkt bereit. Kein Kubernetes, kein Container —
nur der Weg von "Modell auf Platte" zu "HTTP-Antwort".

Start (lokal):
    uvicorn app:app --host 127.0.0.1 --port 8000
Test:
    curl -s localhost:8000/health
    curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \\
         -d '{"TransactionAmt": 150.0, "ProductCD": "W", "card4": "visa", ...}'

Die Datei ist bewusst eigenstaendig: Sie haengt nur von `model.txt` und
`feature_config.json` ab, die das Notebook 10 schreibt.
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

HERE = pathlib.Path(__file__).resolve().parent
MODEL_PATH = pathlib.Path(os.environ.get("FRAUD_MODEL", HERE / "model.txt"))
CONFIG_PATH = pathlib.Path(os.environ.get("FRAUD_CONFIG", HERE / "feature_config.json"))

# ------------------------------------------------------------------ Laden
if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
    raise RuntimeError(
        f"Modell/Konfiguration fehlt ({MODEL_PATH.name}, {CONFIG_PATH.name}). "
        "Zuerst Notebook 10 ausfuehren — es schreibt beide Dateien hierher."
    )

BOOSTER = lgb.Booster(model_file=str(MODEL_PATH))
with open(CONFIG_PATH, encoding="utf-8") as f:
    CFG = json.load(f)

NUM: list[str] = CFG["num_features"]
CAT: list[str] = CFG["cat_features"]
CATMAP: dict[str, dict[str, int]] = CFG["catmap"]
THRESHOLD: float = float(CFG.get("threshold", 0.5))
FEATURES = NUM + CAT
CAT_IDX = list(range(len(NUM), len(NUM) + len(CAT)))

app = FastAPI(title="Fraud Scoring", version="1.0",
              description="Minimales Scoring-API fuer das IEEE-CIS-Fraud-Modell.")


# ---------------------------------------------------------------- Schema
class Transaction(BaseModel):
    """Eine Transaktion. Zahlen sind optional (Modell behandelt fehlende nativ),
    Kategorien optional (unbekannte/fehlende werden auf den NA-Code abgebildet)."""
    TransactionAmt: float = Field(150.0, description="Betrag in Original-Einheit")
    hour_of_day: float = 12.0
    day_of_week: float = 2.0
    D1: float | None = None
    D2: float | None = None
    D4: float | None = None
    D10: float | None = None
    D15: float | None = None
    C1: float | None = None
    C13: float | None = None
    C14: float | None = None
    card1_count: float = 1.0
    card1_addr_span: float | None = None
    addr1_count: float = 1.0
    addr1_card_span: float | None = None
    n_missing_deltas: float = 0.0
    ProductCD: str | None = None
    card4: str | None = None
    card6: str | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    M1: str | None = None
    M2: str | None = None
    M3: str | None = None
    M4: str | None = None
    M5: str | None = None
    M6: str | None = None


def _vektor(t: Transaction) -> np.ndarray:
    """Transaktion -> Modellmatrix (1 x len(FEATURES)).

    ACHTUNG: `log_amount` wird hier aus `TransactionAmt` berechnet — genau wie in
    der dbt-Pipeline (LN(1 + TransactionAmt)). Die Roh-Betragsspalte existiert im
    Modell nicht; wer sie vergisst, verschiebt den Score systematisch.
    """
    d = t.model_dump()
    row_num = {
        "log_amount": float(np.log1p(max(d["TransactionAmt"], 0.0))),
        "hour_of_day": d["hour_of_day"],
        "day_of_week": d["day_of_week"],
        "D1": d["D1"], "D2": d["D2"], "D4": d["D4"], "D10": d["D10"], "D15": d["D15"],
        "C1": d["C1"], "C13": d["C13"], "C14": d["C14"],
        "card1_count": d["card1_count"], "card1_addr_span": d["card1_addr_span"],
        "addr1_count": d["addr1_count"], "addr1_card_span": d["addr1_card_span"],
        "n_missing_deltas": d["n_missing_deltas"],
    }
    nums = np.array([np.nan if row_num[c] is None else row_num[c] for c in NUM],
                    dtype=np.float32)
    codes = []
    for c in CAT:
        v = d.get(c)
        v = "__NA__" if v is None else str(v)
        codes.append(CATMAP[c].get(v, CATMAP[c].get("__NA__", 0)))
    return np.hstack([nums, np.asarray(codes, dtype=np.float32)]).reshape(1, -1)


# ---------------------------------------------------------------- Routen
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_PATH.name,
            "features": len(FEATURES), "threshold": THRESHOLD}


@app.post("/predict")
def predict(t: Transaction) -> dict:
    try:
        score = float(BOOSTER.predict(_vektor(t))[0])
    except Exception as e:  # pragma: no cover - defensiv
        raise HTTPException(status_code=400, detail=f"Scoring fehlgeschlagen: {e}")
    return {"score": round(score, 6),
            "flagged": bool(score >= THRESHOLD),
            "threshold": THRESHOLD}


@app.post("/predict_batch")
def predict_batch(items: list[Transaction]) -> dict:
    if not items:
        raise HTTPException(status_code=400, detail="Leere Liste")
    if len(items) > 1000:
        raise HTTPException(status_code=413, detail="Maximal 1000 Transaktionen pro Aufruf")
    mat = np.vstack([_vektor(t) for t in items])
    scores = BOOSTER.predict(mat)
    return {"scores": [round(float(s), 6) for s in scores],
            "flagged": [bool(s >= THRESHOLD) for s in scores],
            "threshold": THRESHOLD}


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

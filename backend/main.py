"""PredictIQ web API + static frontend.

Run:  python run.py   (then open http://127.0.0.1:8000)
"""
from __future__ import annotations

import io
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import pipeline as pq

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
SAMPLES = ROOT / "sample_data"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_SESSIONS = 25

SAMPLE_INFO = {
    "customer_purchase.csv": ("Customer purchase", "Classification: will a customer buy? Has missing values, "
                              "duplicates, an ID column and outliers."),
    "sales_forecast.csv": ("Store sales", "Regression: predict weekly sales from ad spend, price, season and more."),
}

app = FastAPI(title="PredictIQ", version="1.0.0",
              description="Intelligent predictive analytics: upload, preprocess, explore, train, predict, explain.")
SESSIONS: "OrderedDict[str, pq.Session]" = OrderedDict()


def ok(payload: Any) -> JSONResponse:
    return JSONResponse(pq.jsonable(payload))


def get_session(sid: str) -> pq.Session:
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "Dataset session not found (the server may have restarted). Please upload again.")
    SESSIONS.move_to_end(sid)
    return s


def new_session(filename: str, df: pd.DataFrame) -> JSONResponse:
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = pq.Session(id=sid, filename=filename, raw=df)
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return ok({"session_id": sid, "filename": filename, "profile": pq.profile(df)})


@app.exception_handler(pq.PredictIQError)
async def _user_error(_, exc: pq.PredictIQError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


# ----------------------------------------------------------------------------- models
class PreprocessReq(BaseModel):
    target: str
    task: Literal["auto", "classification", "regression"] = "auto"
    drop_duplicates: bool = True
    numeric_missing: Literal["median", "mean", "drop"] = "median"
    categorical_missing: Literal["most_frequent", "drop"] = "most_frequent"
    outliers: Literal["keep", "clip"] = "keep"
    scale: bool = True
    drop_columns: list[str] = Field(default_factory=list)


class TrainReq(BaseModel):
    models: list[str] | None = None
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    cv_folds: int = Field(5, ge=2, le=10)


class PredictReq(BaseModel):
    values: dict[str, Any]
    model: str | None = None


# ----------------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "sessions": len(SESSIONS)}


@app.get("/api/samples")
def samples():
    return [{"file": f, "title": SAMPLE_INFO.get(f, (f, ""))[0], "description": SAMPLE_INFO.get(f, (f, ""))[1]}
            for f in sorted(p.name for p in SAMPLES.glob("*.csv"))]


@app.post("/api/samples/{name}")
def load_sample(name: str):
    path = SAMPLES / Path(name).name
    if path.suffix != ".csv" or not path.is_file():
        raise HTTPException(404, "Unknown sample dataset.")
    return new_session(path.name, pq.read_csv_bytes(path.read_bytes()))


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 50 MB.")
    if not (file.filename or "").lower().endswith((".csv", ".txt", ".tsv")):
        raise HTTPException(400, "Please upload a .csv file.")
    return new_session(file.filename, pq.read_csv_bytes(raw))


@app.get("/api/sessions/{sid}/profile")
def get_profile(sid: str):
    s = get_session(sid)
    return ok({"filename": s.filename, "profile": pq.profile(s.raw)})


@app.post("/api/sessions/{sid}/preprocess")
def preprocess(sid: str, req: PreprocessReq):
    return ok(pq.preprocess(get_session(sid), req.model_dump()))


@app.get("/api/sessions/{sid}/eda")
def get_eda(sid: str):
    return ok(pq.eda(get_session(sid)))


@app.post("/api/sessions/{sid}/train")
def train(sid: str, req: TrainReq):
    return ok(pq.train(get_session(sid), req.models, req.test_size, req.cv_folds))


@app.get("/api/sessions/{sid}/importance")
def get_importance(sid: str, model: str | None = None):
    return ok(pq.importance(get_session(sid), model))


@app.get("/api/sessions/{sid}/schema")
def get_schema(sid: str):
    return ok(pq.schema(get_session(sid)))


@app.post("/api/sessions/{sid}/predict")
def predict(sid: str, req: PredictReq):
    return ok(pq.predict(get_session(sid), req.values, req.model))


@app.post("/api/sessions/{sid}/predict-csv")
def predict_csv(sid: str, file: UploadFile = File(...), model: str | None = None):
    s = get_session(sid)
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 50 MB.")
    df = pq.read_csv_bytes(raw)
    out = pq.predict_frame(s, df, model)
    return Response(out.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="predictions.csv"'})


@app.get("/api/sessions/{sid}/model")
def download_model(sid: str, model: str | None = None):
    s = get_session(sid)
    buf = io.BytesIO()
    joblib.dump(pq.export_model(s, model), buf)
    return Response(buf.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="predictiq_model.joblib"'})


@app.get("/api/sessions/{sid}/clean.csv")
def download_clean(sid: str):
    s = get_session(sid)
    if s.clean is None:
        raise HTTPException(400, "Run preprocessing first.")
    return Response(s.clean.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="cleaned_dataset.csv"'})


# Frontend last so it never shadows /api
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")

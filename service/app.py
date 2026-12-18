import os
import sys
import json
import math
import time
import logging
import uuid

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
import mlflow
import mlflow.catboost

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel


PROJECT_DIR = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_DIR / "notebooks"

sys.path.insert(0, str(NB_DIR))

from src.train import prepare_features


MODEL_NAME = "real_estate_catboost_c"

MODEL_ALIAS = "champion"

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("prediction_service")


# Конфигурация признаков

with open(
    NB_DIR / "configs" / "models.json",
    encoding="utf-8"
) as f:

    config = json.load(f)


MODEL_CONFIG = config["models"]["catboost_c"]

FEATURES = MODEL_CONFIG["features"]

CAT_FEATURES = MODEL_CONFIG.get("cat_features", [])


# Загрузка модели при запуске сервиса

@asynccontextmanager
async def lifespan(app: FastAPI):

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    client = mlflow.MlflowClient()

    version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS
    )

    model_uri = f"models:/{MODEL_NAME}/{version.version}"

    logger.info(
        "Loading model: %s",
        model_uri
    )

    model = mlflow.catboost.load_model(model_uri)

    if model.feature_names_ != FEATURES:

        raise RuntimeError(
            "Model feature configuration mismatch"
        )

    app.state.model = model
    app.state.version = str(version.version)
    app.state.model_run_id = version.run_id
    app.state.model_uri = model_uri

    logger.info("Model loaded successfully")

    yield


app = FastAPI(

    title="Real Estate Prediction API",

    description=(
        "Prediction of median residential asking "
        "price per square meter"
    ),

    version="1.0.0",

    lifespan=lifespan
)


# Логирование запросов

@app.middleware("http")
async def log_requests(request: Request, call_next):

    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    started = time.perf_counter()

    response = await call_next(request)

    duration_ms = (
        time.perf_counter() - started
    ) * 1000

    logger.info(
        "request_id=%s method=%s path=%s "
        "status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms
    )

    response.headers["X-Request-ID"] = request_id

    return response


# Входные данные

class PredictionRequest(BaseModel):

    features: dict[str, Any]


# Проверка работоспособности

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model")
    }


# Информация о модели

@app.get("/version")
def version():

    return {
        "model_name": MODEL_NAME,
        "model_version": app.state.version,
        "model_run_id": app.state.model_run_id,
        "model_uri": app.state.model_uri,
        "alias": MODEL_ALIAS,
        "feature_count": len(FEATURES)
    }


# Получение предсказания

@app.post("/predict")
def predict(
    payload: PredictionRequest,
    request: Request
):

    features = payload.features

    missing = sorted(
        set(FEATURES) - set(features)
    )

    unexpected = sorted(
        set(features) - set(FEATURES)
    )

    if missing or unexpected:

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid feature set",
                "missing": missing,
                "unexpected": unexpected
            }
        )

    for name in FEATURES:

        value = features[name]

        if value is None:
            continue

        if name in CAT_FEATURES:

            if not isinstance(value, str):

                raise HTTPException(
                    status_code=422,
                    detail=f"{name} must be a string"
                )

        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):

            raise HTTPException(
                status_code=422,
                detail=f"{name} must be numeric"
            )

        else:

            try:
                valid = math.isfinite(value)

            except OverflowError:
                valid = False

            if not valid:

                raise HTTPException(
                    status_code=422,
                    detail=f"{name} must be finite"
                )

    data = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    for name in FEATURES:

        if name not in CAT_FEATURES:

            data[name] = pd.to_numeric(
                data[name],
                errors="raise"
            ).astype(float)

    X = prepare_features(
        data,
        MODEL_CONFIG
    )

    prediction = float(
        app.state.model.predict(X)[0]
    )

    if not math.isfinite(prediction) or prediction <= 0:

        raise HTTPException(
            status_code=500,
            detail="Invalid model prediction"
        )

    return {
        "request_id": request.state.request_id,
        "model_version": app.state.version,
        "prediction": round(prediction, 2),
        "unit": "RUB/m2"
    }
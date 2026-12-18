import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.catboost

from mlflow.models import infer_signature


PROJECT_DIR = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_DIR / "notebooks"
CONFIG_DIR = NB_DIR / "configs"

sys.path.insert(0, str(NB_DIR))

from src.train import train_catboost, prepare_features
from src.evaluate import calculate_metrics


RUN_ID = os.environ["PIPELINE_RUN_ID"]

RUN_DIR = (
    PROJECT_DIR
    / "pipeline_runs"
    / hashlib.sha256(RUN_ID.encode()).hexdigest()[:16]
)

MODEL_NAME = "catboost_c"


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def main():

    # 1. Проверка предыдущего этапа

    manifest_path = RUN_DIR / "dataset_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert manifest["status"] == "OK"
    assert manifest["run_id"] == RUN_ID
    assert manifest["data_version"] == "v2"

    # 2. Загрузка конфигурации модели

    config_path = CONFIG_DIR / "models.json"

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    assert sha256(config_path) == manifest["model_config_sha256"]

    model_config = config["models"][MODEL_NAME]
    target = config["target"]

    assert target == manifest["target"]

    params = {
        "iterations": 500,
        "depth": 5,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "random_seed": config["random_seed"],
        "l2_leaf_reg": 5,
        "thread_count": 4,
        "verbose": False,
        "allow_writing_files": False
    }

    # 3. Загрузка обучающей выборки

    train_files = list(
        RUN_DIR.rglob("train_v2.parquet")
    )

    assert len(train_files) == 1

    train_path = train_files[0]
    data_sha256 = sha256(train_path)

    assert data_sha256 == (
        manifest["outputs"]["train_v2"]["sha256"]
    ), "Контрольная сумма датасета не совпадает"

    train = pd.read_parquet(train_path)

    assert len(train) == 2758
    assert len(model_config["features"]) == 258
    assert train[target].notna().all()
    assert (train[target] > 0).all()
    assert target not in model_config["features"]

    assert set(train["city_name"]) == set(
        config["train_cities"]
    )

    print("Модель:", MODEL_NAME, flush=True)
    print("Наблюдений:", len(train), flush=True)
    print("Признаков:", len(model_config["features"]), flush=True)
    print("DATA CHECK: OK", flush=True)

    # 4. Подключение к MLflow

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment("real_estate_geo_ml")

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_DIR,
        text=True
    ).strip()

    git_dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_DIR,
            text=True
        ).strip()
    )

    # 5. Обучение и логирование

    with mlflow.start_run(
        run_name="catboost_c_v2_airflow"
    ) as run:

        mlflow.log_params(params)

        mlflow.log_params({
            "model_type": "CatBoostRegressor",
            "train_rows": len(train),
            "n_features": len(model_config["features"]),
            "data_version": "v2",
            "data_sha256": data_sha256
        })

        mlflow.set_tags({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "pipeline_run_id": RUN_ID,
            "orchestrator": "airflow",
            "lifecycle_version": "v2",
            "train_period": "2024Q1-2025Q2",
            "train_cities": "Krasnodar, Volgograd"
        })

        print("Начинаем обучение", flush=True)

        model = train_catboost(
            data=train,
            target=target,
            model_config=model_config,
            params=params
        )

        X_train = prepare_features(
            train,
            model_config
        )

        predictions = model.predict(X_train)

        metrics = calculate_metrics(
            train[target],
            predictions
        )

        mlflow.log_metrics({
            f"train_{key}": value
            for key, value in metrics.items()
        })

        for key, value in metrics.items():
            print(f"{key}: {value:.4f}", flush=True)

        # 6. Сохранение артефактов

        mlflow.log_dict(
            model_config,
            "feature_config.json"
        )

        mlflow.log_artifact(
            str(manifest_path),
            artifact_path="lineage"
        )

        mlflow.log_artifact(
            str(config_path),
            artifact_path="configs"
        )

        for filename in ["train.py", "evaluate.py"]:

            mlflow.log_artifact(
                str(NB_DIR / "src" / filename),
                artifact_path="source"
            )

        mlflow.log_artifact(
            str(Path(__file__)),
            artifact_path="source"
        )

        importance = pd.DataFrame({
            "feature": model_config["features"],
            "importance": model.get_feature_importance()
        }).sort_values(
            "importance",
            ascending=False
        )

        mlflow.log_text(
            importance.to_csv(index=False),
            "feature_importance.csv"
        )

        signature = infer_signature(
            X_train,
            predictions
        )

        model_info = mlflow.catboost.log_model(
            cb_model=model,
            name="model",
            signature=signature
        )

        training_manifest = {
            "status": "OK",
            "run_id": RUN_ID,
            "mlflow_run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "model_name": MODEL_NAME,
            "data_version": "v2",
            "data_sha256": data_sha256,
            "dataset_manifest_sha256": sha256(manifest_path),
            "model_config_sha256": sha256(config_path),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "training_script_sha256": sha256(Path(__file__)),
            "train_rows": len(train),
            "feature_count": len(model_config["features"]),
            "params": params,
            "metrics": metrics
        }

    # 7. Передача результатов следующему этапу

    output_path = RUN_DIR / "training_manifest.json"

    temporary = output_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            training_manifest,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(output_path)

    print("MLflow Run ID:", training_manifest["mlflow_run_id"])
    print("Model URI:", training_manifest["model_uri"])
    print("TRAIN MODEL: SUCCESS")


if __name__ == "__main__":

    main()
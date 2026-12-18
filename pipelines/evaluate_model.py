import os
import sys
import json
import hashlib
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.catboost


PROJECT_DIR = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_DIR / "notebooks"
CONFIG_DIR = NB_DIR / "configs"

sys.path.insert(0, str(NB_DIR))

from src.train import prepare_features
from src.evaluate import calculate_metrics
from train_model import sha256


RUN_ID = os.environ["PIPELINE_RUN_ID"]

RUN_DIR = (
    PROJECT_DIR
    / "pipeline_runs"
    / hashlib.sha256(RUN_ID.encode()).hexdigest()[:16]
)

REFERENCE_URI = "models:/real_estate_catboost_c/1"

# оценка качества модели
def main():

    # Проверка предыдущих этапов

    dataset_path = RUN_DIR / "dataset_manifest.json"
    training_path = RUN_DIR / "training_manifest.json"

    dataset_manifest = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    training_manifest = json.loads(
        training_path.read_text(encoding="utf-8")
    )

    assert dataset_manifest["status"] == "OK"
    assert training_manifest["status"] == "OK"

    assert dataset_manifest["run_id"] == RUN_ID
    assert training_manifest["run_id"] == RUN_ID

    assert sha256(dataset_path) == (
        training_manifest["dataset_manifest_sha256"]
    )

    # 2. Загрузка конфигурации

    config_path = CONFIG_DIR / "models.json"

    assert sha256(config_path) == (
        training_manifest["model_config_sha256"]
    )

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    model_config = config["models"]["catboost_c"]
    target = config["target"]

    # Загрузка и проверка датасетов

    datasets = {}

    expected_rows = {
        "train_v2": 2758,
        "test_temporal": 1172,
        "test_spatial": 573
    }

    for name, rows in expected_rows.items():

        files = list(
            RUN_DIR.rglob(f"{name}.parquet")
        )

        assert len(files) == 1

        path = files[0]

        assert sha256(path) == (
            dataset_manifest["outputs"][name]["sha256"]
        )

        data = pd.read_parquet(path)

        assert len(data) == rows
        assert data[target].notna().all()
        assert (data[target] > 0).all()

        datasets[name] = data

        print(f"{name}: {len(data)} строк", flush=True)

    train = datasets["train_v2"]

    assert sha256(
        next(RUN_DIR.rglob("train_v2.parquet"))
    ) == training_manifest["data_sha256"]

    for name in ["test_temporal", "test_spatial"]:

        assert set(train["cluster_id"]).isdisjoint(
            datasets[name]["cluster_id"]
        )

    assert set(train["cell_id"]).isdisjoint(
        datasets["test_spatial"]["cell_id"]
    )

    baseline = float(train[target].median())

    print("Baseline:", baseline, flush=True)

    # Подключение к MLflow

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment("real_estate_geo_ml")

    # Загрузка моделей

    candidate_uri = training_manifest["model_uri"]

    print("Загрузка модели V1", flush=True)

    reference_model = mlflow.catboost.load_model(
        REFERENCE_URI
    )

    print("Загрузка модели V2", flush=True)

    candidate_model = mlflow.catboost.load_model(
        candidate_uri
    )

    # Оценка качества

    results = {}
    predictions_all = []

    with mlflow.start_run(
        run_name="evaluation_v2_airflow"
    ) as run:

        mlflow.set_tags({
            "pipeline_run_id": RUN_ID,
            "training_run_id": training_manifest["mlflow_run_id"],
            "stage": "evaluation",
            "candidate_uri": candidate_uri,
            "reference_uri": REFERENCE_URI
        })

        mlflow.log_param("baseline_value", baseline)

        for test_name in ["temporal", "spatial"]:

            data = datasets[f"test_{test_name}"]

            X = prepare_features(
                data,
                model_config
            )

            y = data[target]

            predictions = {
                "baseline": [baseline] * len(data),
                "reference": reference_model.predict(X),
                "candidate": candidate_model.predict(X)
            }

            results[test_name] = {}

            print("=" * 60, flush=True)
            print("Тест:", test_name, flush=True)

            for name, prediction in predictions.items():

                metrics = calculate_metrics(
                    y,
                    prediction
                )

                results[test_name][name] = metrics

                mlflow.log_metrics({
                    f"{test_name}_{name}_{key}": value
                    for key, value in metrics.items()
                })

                print(
                    f"{name}: "
                    f"MAE={metrics['mae']:.2f}, "
                    f"MAPE={metrics['mape']:.2f}%, "
                    f"R2={metrics['r2']:.3f}",
                    flush=True
                )

                prediction_df = data[
                    [
                        "cluster_id",
                        "cell_id",
                        "city_name",
                        "quarter"
                    ]
                ].copy()

                prediction_df["test"] = test_name
                prediction_df["model"] = name
                prediction_df["actual"] = y.to_numpy()
                prediction_df["prediction"] = prediction

                prediction_df["error"] = (
                    prediction_df["prediction"]
                    - prediction_df["actual"]
                )

                predictions_all.append(prediction_df)

        # Сохранение предсказаний

        predictions_df = pd.concat(
            predictions_all,
            ignore_index=True
        )

        prediction_path = RUN_DIR / "evaluation_predictions.parquet"

        predictions_df.to_parquet(
            prediction_path,
            index=False
        )

        mlflow.log_artifact(str(prediction_path))
        mlflow.log_dict(results, "evaluation_metrics.json")
        mlflow.log_artifact(str(training_path), artifact_path="lineage")

        evaluation_manifest = {
            "status": "OK",
            "run_id": RUN_ID,
            "mlflow_run_id": run.info.run_id,
            "training_run_id": training_manifest["mlflow_run_id"],
            "training_manifest_sha256": sha256(training_path),
            "candidate_uri": candidate_uri,
            "reference_uri": REFERENCE_URI,
            "baseline_value": baseline,
            "predictions_sha256": sha256(prediction_path),
            "results": results
        }

    # Передача результатов в Quality Gate

    output_path = RUN_DIR / "evaluation_manifest.json"

    temporary = output_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            evaluation_manifest,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(output_path)

    print("EVALUATE MODEL: SUCCESS", flush=True)


if __name__ == "__main__":

    main()
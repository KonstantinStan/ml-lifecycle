import os
import sys
import json
import hashlib
from pathlib import Path

import mlflow


PROJECT_DIR = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_DIR / "notebooks"
CONFIG_DIR = NB_DIR / "configs"

sys.path.insert(0, str(NB_DIR))

from train_model import sha256


RUN_ID = os.environ["PIPELINE_RUN_ID"]

RUN_DIR = (
    PROJECT_DIR
    / "pipeline_runs"
    / hashlib.sha256(RUN_ID.encode()).hexdigest()[:16]
)

REGISTERED_NAME = "real_estate_catboost_c"


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def main():

    # 1. Проверка манифестов

    training_path = RUN_DIR / "training_manifest.json"
    evaluation_path = RUN_DIR / "evaluation_manifest.json"
    gate_path = RUN_DIR / "quality_gate_manifest.json"

    training = json.loads(
        training_path.read_text(encoding="utf-8")
    )

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    gate = json.loads(
        gate_path.read_text(encoding="utf-8")
    )

    for manifest in [training, evaluation, gate]:

        require(
            manifest["run_id"] == RUN_ID,
            "Pipeline run ID mismatch"
        )

    require(
        training["status"] == "OK",
        "Training failed"
    )

    require(
        evaluation["status"] == "OK",
        "Evaluation failed"
    )

    require(
        gate["status"] == "PASS"
        and gate["passed"]
        and gate["mode"] == "normal",
        "RELEASE BLOCKED: Quality Gate not passed"
    )

    require(
        sha256(evaluation_path)
        == gate["evaluation_manifest_sha256"],
        "Evaluation manifest changed"
    )

    require(
        sha256(training_path)
        == evaluation["training_manifest_sha256"],
        "Training manifest changed"
    )

    config_path = CONFIG_DIR / "quality_gate.json"

    require(
        sha256(config_path) == gate["gate_config_sha256"],
        "Quality Gate configuration changed"
    )

    require(
        gate["config"] == json.loads(
            config_path.read_text(encoding="utf-8")
        ),
        "Invalid release criteria"
    )

    candidate_uri = training["model_uri"]

    require(
        candidate_uri
        == gate["candidate_uri"]
        == evaluation["candidate_uri"],
        "Model URI mismatch"
    )

    print("RELEASE CHECK: OK", flush=True)

    # 2. Подключение к MLflow

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment("real_estate_geo_ml")

    client = mlflow.MlflowClient()

    # 3. Проверка существующих версий

    versions = client.search_model_versions(
        f"name='{REGISTERED_NAME}'"
    )

    existing = [
        version
        for version in versions
        if (
            version.run_id == training["mlflow_run_id"]
            or version.source == candidate_uri
        )
    ]

    if existing:

        registered = max(
            existing,
            key=lambda v: int(v.version)
        )

        print(
            "Модель уже зарегистрирована:",
            registered.version
        )

    else:

        registered = mlflow.register_model(
            model_uri=candidate_uri,
            name=REGISTERED_NAME
        )

    version = str(registered.version)

    require(
        registered.status == "READY",
        "Registered model is not ready"
    )

    # 4. Определение версии для отката

    model = client.get_registered_model(
        REGISTERED_NAME
    )

    aliases = model.aliases or {}

    previous_champion = aliases.get("champion")

    if previous_champion and str(previous_champion) != version:

        rollback_version = str(previous_champion)

    else:

        rollback_version = str(
            aliases.get(
                "rollback",
                evaluation["reference_uri"].split("/")[-1]
            )
        )

    rollback_model = client.get_model_version(
        REGISTERED_NAME,
        rollback_version
    )

    require(
        rollback_model.status == "READY",
        "Rollback model is not ready"
    )

    require(
        rollback_version != version,
        "Rollback version equals candidate version"
    )

    # 5. Добавление метаданных релиза

    tags = {
        "release_status": "approved",
        "lifecycle_version": training["data_version"],
        "pipeline_run_id": RUN_ID,
        "training_run_id": training["mlflow_run_id"],
        "evaluation_run_id": evaluation["mlflow_run_id"],
        "quality_gate_run_id": gate["mlflow_run_id"],
        "data_sha256": training["data_sha256"]
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            REGISTERED_NAME,
            version,
            key,
            str(value)
        )

    # 6. Назначение алиасов

    client.set_registered_model_alias(
        REGISTERED_NAME,
        "rollback",
        rollback_version
    )

    client.set_registered_model_alias(
        REGISTERED_NAME,
        "champion",
        version
    )

    champion = client.get_model_version_by_alias(
        REGISTERED_NAME,
        "champion"
    )

    require(
        str(champion.version) == version,
        "Champion assignment failed"
    )

    # 7. Логирование релиза

    with mlflow.start_run(
        run_name="publish_model_v2"
    ) as run:

        mlflow.log_params({
            "registered_name": REGISTERED_NAME,
            "registered_version": version,
            "rollback_version": rollback_version,
            "release_alias": "champion"
        })

        mlflow.set_tags({
            "pipeline_run_id": RUN_ID,
            "training_run_id": training["mlflow_run_id"],
            "quality_gate_run_id": gate["mlflow_run_id"],
            "release_status": "PUBLISHED"
        })

        release = {
            "status": "PUBLISHED",
            "run_id": RUN_ID,
            "mlflow_run_id": run.info.run_id,
            "model_name": REGISTERED_NAME,
            "registered_version": version,
            "candidate_uri": candidate_uri,
            "production_uri": (
                f"models:/{REGISTERED_NAME}@champion"
            ),
            "rollback_version": rollback_version,
            "previous_champion": previous_champion,
            "training_run_id": training["mlflow_run_id"],
            "evaluation_run_id": evaluation["mlflow_run_id"],
            "quality_gate_run_id": gate["mlflow_run_id"],
            "quality_gate_manifest_sha256": sha256(gate_path)
        }

        mlflow.log_dict(
            release,
            "release_manifest.json"
        )

    # 8. Сохранение результата

    output_path = RUN_DIR / "release_manifest.json"

    temporary = output_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            release,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(output_path)

    print("=" * 60)
    print("Модель:", REGISTERED_NAME)
    print("Champion:", version)
    print("Rollback:", rollback_version)
    print("PUBLISH MODEL: SUCCESS")


if __name__ == "__main__":

    main()
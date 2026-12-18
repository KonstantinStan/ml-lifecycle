import os
import sys
import json
import hashlib
import argparse
from pathlib import Path

import mlflow


PROJECT_DIR = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_DIR / "notebooks"
CONFIG_DIR = NB_DIR / "configs"

sys.path.insert(0, str(NB_DIR))

from src.quality_gate import check_quality_gate
from train_model import sha256


RUN_ID = os.environ["PIPELINE_RUN_ID"]

RUN_DIR = (
    PROJECT_DIR
    / "pipeline_runs"
    / hashlib.sha256(RUN_ID.encode()).hexdigest()[:16]
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--negative-test",
        action="store_true"
    )

    args = parser.parse_args()

    # 1. Проверка предыдущего этапа

    evaluation_path = RUN_DIR / "evaluation_manifest.json"
    training_path = RUN_DIR / "training_manifest.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    assert evaluation["status"] == "OK"
    assert evaluation["run_id"] == RUN_ID

    assert sha256(training_path) == (
        evaluation["training_manifest_sha256"]
    )

    # 2. Загрузка критериев качества

    config_path = CONFIG_DIR / "quality_gate.json"

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    mode = "normal"

    # Демонстрация блокировки публикации

    if args.negative_test:

        config["max_mape_pct"] = 0.0
        mode = "negative_test"

        print("NEGATIVE TEST MODE", flush=True)

    # 3. Проверка качества

    test_name = config["evaluation_dataset"].removeprefix(
        "test_"
    )

    metrics = evaluation["results"][test_name]

    result = check_quality_gate(
        candidate=metrics["candidate"],
        reference=metrics["reference"],
        baseline=metrics["baseline"],
        config=config
    )

    spatial_result = check_quality_gate(
        candidate=evaluation["results"]["spatial"]["candidate"],
        reference=evaluation["results"]["spatial"]["reference"],
        baseline=evaluation["results"]["spatial"]["baseline"],
        config=config
    )

    passed = result["passed"]

    if config["spatial_test_required_for_release"]:

        passed = passed and spatial_result["passed"]

    status = "PASS" if passed else "BLOCKED"

    print("=" * 60)
    print("QUALITY GATE")
    print("Режим:", mode)
    print("MAE growth:", round(result["mae_growth_vs_v1_pct"], 3))
    print(
        "Baseline improvement:",
        round(result["mae_improvement_vs_baseline_pct"], 3)
    )
    print("MAPE:", round(result["mape_pct"], 3))

    for name, value in result["checks"].items():

        print(f"{name}: {'PASS' if value else 'FAIL'}")

    print("Итог:", status)

    # 4. Логирование в MLflow

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment("real_estate_geo_ml")

    with mlflow.start_run(
        run_name=f"quality_gate_v2_{mode}"
    ) as run:

        mlflow.log_params(config)

        mlflow.set_tags({
            "pipeline_run_id": RUN_ID,
            "evaluation_run_id": evaluation["mlflow_run_id"],
            "training_run_id": evaluation["training_run_id"],
            "quality_gate_status": status,
            "mode": mode
        })

        mlflow.log_metrics({
            "mae_growth_vs_v1_pct":
                result["mae_growth_vs_v1_pct"],

            "mae_improvement_vs_baseline_pct":
                result["mae_improvement_vs_baseline_pct"],

            "mape_pct": result["mape_pct"],

            "quality_gate_passed": int(passed)
        })

        gate_manifest = {
            "status": status,
            "passed": passed,
            "mode": mode,
            "run_id": RUN_ID,
            "mlflow_run_id": run.info.run_id,
            "evaluation_run_id": evaluation["mlflow_run_id"],
            "training_run_id": evaluation["training_run_id"],
            "candidate_uri": evaluation["candidate_uri"],
            "evaluation_manifest_sha256": sha256(evaluation_path),
            "gate_config_sha256": sha256(config_path),
            "config": config,
            "primary_result": result,
            "spatial_result": spatial_result
        }

        mlflow.log_dict(
            gate_manifest,
            "quality_gate_result.json"
        )

    # 5. Сохранение решения

    output_path = RUN_DIR / "quality_gate_manifest.json"

    temporary = output_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            gate_manifest,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(output_path)

    # 6. Блокировка дальнейшего выполнения

    if not passed or mode != "normal":

        print("QUALITY GATE: RELEASE BLOCKED", flush=True)

        sys.exit(1)

    print("QUALITY GATE: SUCCESS", flush=True)


if __name__ == "__main__":

    main()
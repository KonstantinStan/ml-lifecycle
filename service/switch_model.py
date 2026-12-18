import os
import argparse

import mlflow


MODEL_NAME = "real_estate_catboost_c"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--version", default=None)

    parser.add_argument(
        "--reason",
        required=True
    )

    args = parser.parse_args()

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    mlflow.set_experiment("real_estate_geo_ml")

    client = mlflow.MlflowClient()

    current = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    rollback = client.get_model_version_by_alias(
        MODEL_NAME,
        "rollback"
    )

    target_version = (
        args.version
        if args.version is not None
        else str(rollback.version)
    )

    target = client.get_model_version(
        MODEL_NAME,
        target_version
    )

    if target.status != "READY":

        raise RuntimeError("Target model is not ready")

    if (
        target_version != str(rollback.version)
        and target.tags.get("release_status") != "approved"
    ):

        raise RuntimeError(
            "Target model is not approved for release"
        )

    print("Текущая версия:", current.version)
    print("Целевая версия:", target.version)

    if str(current.version) == target_version:

        print("Модель уже активна")
        return

    with mlflow.start_run(
        run_name="model_version_switch"
    ):

        mlflow.log_params({
            "model_name": MODEL_NAME,
            "previous_version": current.version,
            "target_version": target_version,
            "reason": args.reason
        })

        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            target_version
        )

        active = client.get_model_version_by_alias(
            MODEL_NAME,
            "champion"
        )

        if str(active.version) != target_version:

            raise RuntimeError("Version switch failed")

        mlflow.set_tag(
            "switch_status",
            "SUCCESS"
        )

    print("Активная версия:", active.version)
    print("MODEL SWITCH: SUCCESS")


if __name__ == "__main__":

    main()
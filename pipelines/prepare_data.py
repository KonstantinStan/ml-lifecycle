import os
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import mlflow

from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


PROJECT_DIR = Path(__file__).resolve().parents[1]

NB_DIR = PROJECT_DIR / "notebooks"

RUN_ID = os.environ.get(
    "PIPELINE_RUN_ID",
    "local_test"
)

run_key = hashlib.sha256(
    RUN_ID.encode()
).hexdigest()[:16]

RUN_DIR = PROJECT_DIR / "pipeline_runs" / run_key

RUN_DIR.mkdir(parents=True, exist_ok=True)


def get_engine():

    config = dotenv_values(
        PROJECT_DIR / ".env"
    )

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=config["DB_USER"],
        password=config["DB_PASSWORD"],
        host=os.environ.get(
            "PIPELINE_DB_HOST",
            config["DB_HOST"]
        ),
        port=int(config["DB_PORT"]),
        database=config["DB_NAME"]
    )

    return create_engine(
        url,
        connect_args={"connect_timeout": 10}
    )


def check_database():

    engine = get_engine()

    tables = {
        "cian.observations": 6097,
        "cian.cells": 1164,
        "cian.calculation_points": 3087,
        "cian.cell_point_mapping": 5820
    }

    results = {}

    try:

        with engine.connect() as conn:

            database = conn.execute(
                text("SELECT current_database()")
            ).scalar()

            if database != "DIPLOM":
                raise ValueError(
                    f"Unexpected database: {database}"
                )

            print("Database:", database)

            for table, expected in tables.items():

                count = conn.execute(
                    text(f"SELECT COUNT(*) FROM {table}")
                ).scalar()

                if count != expected:
                    raise ValueError(
                        f"{table}: expected {expected}, "
                        f"got {count}"
                    )

                results[table] = count

                print(f"{table}: {count} — OK")

    finally:

        engine.dispose()

    return results


def check_mlflow():

    uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    client = mlflow.MlflowClient()

    experiment = client.get_experiment_by_name(
        "real_estate_geo_ml"
    )

    if experiment is None:
        raise RuntimeError(
            "MLflow experiment not found"
        )

    print("MLflow: OK")

    print(
        "Experiment ID:",
        experiment.experiment_id
    )

    models = {}

    for version in ["v1", "v2"]:

        with open(
            NB_DIR / "configs" / f"runs_{version}.json",
            encoding="utf-8"
        ) as f:

            runs = json.load(f)

        info = runs["catboost_c"]

        registered = client.get_model_version(
            name=info["registered_name"],
            version=info["registered_version"]
        )

        models[version] = {
            "name": registered.name,
            "version": str(registered.version),
            "run_id": registered.run_id
        }

        print(
            registered.name,
            registered.version,
            "— OK"
        )

    return {
        "experiment_id": experiment.experiment_id,
        "models": models
    }


def main():

    print("Pipeline run:", RUN_ID)

    output = RUN_DIR / "prepare_data.json"

    # Удаляем устаревший результат при повторной попытке
    output.unlink(missing_ok=True)

    database_info = check_database()

    mlflow_info = check_mlflow()

    manifest = {
        "run_id": RUN_ID,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "OK",
        "database": database_info,
        "mlflow": mlflow_info
    }

    temporary = output.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(output)

    print("Manifest:", output)
    print("PREPARE DATA: SUCCESS")


if __name__ == "__main__":

    main()
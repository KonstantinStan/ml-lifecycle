from pathlib import Path
from datetime import timedelta

import pendulum

from airflow.sdk import DAG

from airflow.providers.standard.operators.bash import (
    BashOperator
)


PROJECT_DIR = Path(
    "/mnt/e/!Диплом + МЛ"
)

ML_PYTHON = (
    Path.home()
    / "airflow_ml"
    / "ml_venv"
    / "bin"
    / "python"
)


TASK_ENV = {
    "PROJECT_DIR": str(PROJECT_DIR),

    "ML_PYTHON": str(ML_PYTHON),

    "PIPELINE_DB_HOST": "172.20.64.1",

    "MLFLOW_TRACKING_URI": (
        "http://172.20.64.1:5000"
    ),

    "PIPELINE_RUN_ID": "{{ run_id }}",

    "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",

    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "1",

    "PYTHONUNBUFFERED": "1"
}


with DAG(

    dag_id="real_estate_ml_lifecycle",

    description=(
        "Geospatial ML lifecycle pipeline"
    ),

    start_date=pendulum.datetime(
        2025, 1, 1, tz="UTC"
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    default_args={
        "owner": "ml",
        "retries": 1,
        "retry_delay": timedelta(seconds=30)
    },

    tags=[
        "ml",
        "postgis",
        "catboost",
        "mlflow"
    ]

) as dag:

    prepare_data = BashOperator(

        task_id="prepare_data",

        bash_command=(
            'set -e; '
            '"$ML_PYTHON" '
            '"$PROJECT_DIR/pipelines/prepare_data.py"'
        ),

        env=TASK_ENV,

        append_env=True,

        skip_on_exit_code=None,

        execution_timeout=timedelta(minutes=5)
    )
    calculate_geo_features = BashOperator(

        task_id="calculate_geo_features",

        bash_command=(
            'set -e; '
            '"$ML_PYTHON" '
            '"$PROJECT_DIR/pipelines/'
            'calculate_geo_features.py"'
        ),

        env=TASK_ENV,

        append_env=True,

        skip_on_exit_code=None,

        execution_timeout=timedelta(hours=2)
    )

    prepare_data >> calculate_geo_features

    build_dataset = BashOperator(

        task_id="build_dataset",

        bash_command=(
            'set -e; '
            '"$ML_PYTHON" '
            '"$PROJECT_DIR/pipelines/'
            'build_dataset.py"'
        ),

        env=TASK_ENV,

        append_env=True,

        skip_on_exit_code=None,

        execution_timeout=timedelta(minutes=10)
    )

    calculate_geo_features >> build_dataset
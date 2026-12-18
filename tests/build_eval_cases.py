import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "notebooks/data/versioned"

MODEL_VERSION = "4"


config = json.loads(
    (ROOT / "notebooks/configs/models.json").read_text(
        encoding="utf-8"
    )
)

model_config = config["models"]["catboost_c"]

features = model_config["features"]

cat_features = model_config.get("cat_features", [])

target = config["target"]


# Поиск опубликованной модели

releases = []

for path in (ROOT / "pipeline_runs").glob(
    "*/release_manifest.json"
):

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    if (
        manifest["status"] == "PUBLISHED"
        and manifest["registered_version"] == MODEL_VERSION
    ):

        releases.append(path)

assert releases, "Не найден манифест релиза"


release_path = max(
    releases,
    key=lambda p: p.stat().st_mtime
)


# Эталонные предсказания

predictions = pd.read_parquet(
    release_path.parent / "evaluation_predictions.parquet"
)

predictions = (
    predictions.loc[predictions["model"] == "candidate"]
    .set_index(["test", "cluster_id"])
)

assert predictions.index.is_unique


# Обычные и граничные наблюдения

cases = []

positions = {
    "min_price": (0.0, "boundary"),
    "lower_middle": (0.33, "normal"),
    "upper_middle": (0.66, "normal"),
    "max_price": (1.0, "boundary")
}

for test_name in ["temporal", "spatial"]:

    data = pd.read_parquet(
        DATA_DIR / f"test_{test_name}.parquet"
    )

    data = data.sort_values(
        [target, "cluster_id"]
    ).reset_index(drop=True)

    for name, (quantile, category) in positions.items():

        position = round(
            quantile * (len(data) - 1)
        )

        row = data.iloc[position]

        expected = predictions.loc[
            (test_name, row["cluster_id"]),
            "prediction"
        ]

        cases.append({
            "case_id": f"{test_name}_{name}",
            "category": category,
            "dataset": test_name,
            "request": {
                "features": json.loads(
                    row[features].to_json(
                        double_precision=15
                    )
                )
            },
            "expected_status": 200,
            "model_version": MODEL_VERSION,
            "actual": float(row[target]),
            "expected_prediction": round(float(expected), 2)
        })


# Некорректные запросы

valid = cases[0]["request"]["features"]

numeric_feature = next(
    f for f in features
    if f not in cat_features
)

invalid_cases = {
    "missing_feature": {
        "features": {
            k: v
            for k, v in valid.items()
            if k != numeric_feature
        }
    },

    "unexpected_feature": {
        "features": {
            **valid,
            "unknown_feature": 123
        }
    },

    "incorrect_type": {
        "features": {
            **valid,
            numeric_feature: "incorrect"
        }
    },

    "empty_features": {
        "features": {}
    }
}

for name, payload in invalid_cases.items():

    cases.append({
        "case_id": name,
        "category": "invalid",
        "request": payload,
        "expected_status": 422
    })


# Сохранение тестовых случаев

output = ROOT / "tests/eval_cases.jsonl"

with output.open("w", encoding="utf-8") as f:

    for case in cases:

        f.write(
            json.dumps(
                case,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )

print("Создано тестовых случаев:", len(cases))

print(
    pd.DataFrame(cases)["category"].value_counts()
)

print("Файл:", output)
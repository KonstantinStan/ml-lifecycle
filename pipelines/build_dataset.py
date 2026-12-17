import ast
import json
import hashlib

import numpy as np
import pandas as pd

from sqlalchemy import text

from prepare_data import (
    get_engine,
    NB_DIR,
    RUN_DIR,
    RUN_ID
)

from calculate_geo_features import save_parquet


CONFIG_DIR = NB_DIR / "configs"

VERSIONED_DIR = NB_DIR / "data" / "versioned"


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def compare_with_versioned(data, filename):

    path = VERSIONED_DIR / filename

    reference = pd.read_parquet(path)

    # Проверяем состав столбцов
    assert set(data.columns) == set(reference.columns)

    # Приводим к одинаковому порядку
    actual = (
        data[reference.columns]
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    reference = (
        reference
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    # Идентификаторы должны совпасть точно
    pd.testing.assert_frame_equal(
        actual[["cluster_id", "cell_id"]],
        reference[["cluster_id", "cell_id"]],
        check_dtype=False,
        check_exact=True
    )

    # Допускаем минимальные различия float
    pd.testing.assert_frame_equal(
        actual,
        reference,
        check_dtype=False,
        check_categorical=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-8
    )

    print(
        f"DVC reference {filename}: OK",
        flush=True
    )

    return {
        "filename": filename,
        "sha256": sha256(path),
        "status": "MATCH"
    }


def main():

    manifest_path = RUN_DIR / "dataset_manifest.json"

    manifest_path.unlink(missing_ok=True)

    # ==============================================
    # 1. Конфигурация
    # ==============================================

    feature_config = read_json(
        CONFIG_DIR / "features.json"
    )

    model_config = read_json(
        CONFIG_DIR / "models.json"
    )

    TARGET = feature_config["target"]

    BASE_FEATURES = feature_config["base_features"]
    TIME_FEATURES = feature_config["time_features"]

    CIAN_GEO_FEATURES = (
        feature_config["cian_geo_features"]
    )

    TRAIN_CITIES = model_config["train_cities"]
    TEST_CITY = model_config["test_city"]

    MODEL_C_FEATURES = (
        model_config["models"]["catboost_c"]["features"]
    )

    assert model_config["target"] == TARGET

    assert len(MODEL_C_FEATURES) == 258

    assert len(set(MODEL_C_FEATURES)) == 258

    assert TARGET not in MODEL_C_FEATURES

    assert not any(
        c.startswith("prices_")
        for c in MODEL_C_FEATURES
    )

    # ==============================================
    # 2. Результаты предыдущей задачи
    # ==============================================

    geo_manifest = read_json(
        RUN_DIR / "geo_features_manifest.json"
    )

    assert geo_manifest["status"] == "OK"
    assert geo_manifest["run_id"] == RUN_ID

    def load_geo(key):

        info = geo_manifest["outputs"][key]

        path = RUN_DIR / info["filename"]

        assert sha256(path) == info["sha256"]

        data = pd.read_parquet(path)

        assert len(data) == info["rows"]
        assert len(data.columns) == info["columns"]

        return data

    # ==============================================
    # 3. Загрузка наблюдений из PostGIS
    # ==============================================

    engine = get_engine()

    try:

        df = pd.read_sql(
            text("""
                SELECT
                    o.*,
                    c.cell_id
                FROM cian.observations AS o
                JOIN cian.cells AS c
                    ON o.city_name = c.city_name
                    AND o.boundary = c.boundary
                ORDER BY o.cluster_id
            """),
            engine
        )

    finally:

        engine.dispose()

    df = df.drop(
        columns=["geom"],
        errors="ignore"
    )

    assert len(df) == 6097
    assert df["cluster_id"].is_unique
    assert df["cell_id"].nunique() == 1164

    print("Наблюдений:", len(df))

    # ==============================================
    # 4. Препроцессинг
    # ==============================================

    renovation_lists = df[
        "renovation_type"
    ].apply(ast.literal_eval)

    for renovation in [
        "cosmetic", "euro", "design", "no"
    ]:

        df[f"renovation_{renovation}"] = (
            renovation_lists.apply(
                lambda values: int(
                    renovation in values
                )
            )
        )

    df["period_start"] = pd.to_datetime(
        df["period_start"]
    )

    df["year"] = df["period_start"].dt.year

    df["quarter_num"] = (
        df["period_start"].dt.quarter
    )

    df["time_idx"] = (
        (df["year"] - 2024) * 4
        + df["quarter_num"] - 1
    )

    ID_COLUMNS = [
        "cluster_id",
        "cell_id",
        "city_name",
        "year",
        "quarter"
    ]

    df_base = df[
        ID_COLUMNS
        + BASE_FEATURES
        + TIME_FEATURES
        + CIAN_GEO_FEATURES
        + [TARGET]
    ].copy()

    print("Базовый датасет:", df_base.shape)

    # ==============================================
    # 5. Загрузка геопризнаков Airflow
    # ==============================================

    osm_2024 = load_geo("osm_2024")
    osm_2025 = load_geo("osm_2025")

    population = load_geo("population")

    degurba = load_geo("degurba")

    osm_2024["year"] = 2024
    osm_2025["year"] = 2025

    osm_all = pd.concat(
        [osm_2024, osm_2025],
        ignore_index=True
    )

    # ==============================================
    # 6. Объединение признаков
    # ==============================================

    df_full = (
        df_base
        .merge(
            osm_all,
            on=["cell_id", "year"],
            how="left",
            validate="many_to_one"
        )
        .merge(
            population,
            on="cell_id",
            how="left",
            validate="many_to_one"
        )
        .merge(
            degurba[[
                "cell_id",
                "degurba_l1",
                "degurba_l2"
            ]],
            on="cell_id",
            how="left",
            validate="many_to_one"
        )
    )

    assert len(df_full) == 6097

    assert df_full["cluster_id"].is_unique

    assert df_full.columns.is_unique

    OWN_GEO_FEATURES = [
        c for c in df_full.columns
        if c not in df_base.columns
    ]

    assert len(OWN_GEO_FEATURES) == 234

    assert df_full[
        OWN_GEO_FEATURES
    ].notna().all().all()

    assert set(MODEL_C_FEATURES).issubset(
        df_full.columns
    )

    expected_model_features = (
        BASE_FEATURES
        + TIME_FEATURES
        + CIAN_GEO_FEATURES
        + [
            c for c in OWN_GEO_FEATURES
            if c != "degurba_l1"
        ]
    )

    assert set(MODEL_C_FEATURES) == set(
        expected_model_features
    )

    assert np.isfinite(
        df_full[TARGET].to_numpy(dtype=float)
    ).all()

    assert (df_full[TARGET] > 0).all()

    print("Полный датасет:", df_full.shape)
    print("Признаков модели C:", len(MODEL_C_FEATURES))

    # ==============================================
    # 7. Разбиение на выборки
    # ==============================================

    train_city_mask = df_full[
        "city_name"
    ].isin(TRAIN_CITIES)

    test_city_mask = df_full[
        "city_name"
    ].eq(TEST_CITY)

    time_idx = df_full["time_idx"]

    datasets = {

        "train_v1": df_full.loc[
            train_city_mask
            & (time_idx <= 3)
        ].copy(),

        "monitoring_v1": df_full.loc[
            train_city_mask
            & time_idx.between(4, 5)
        ].copy(),

        "train_v2": df_full.loc[
            train_city_mask
            & (time_idx <= 5)
        ].copy(),

        "test_temporal": df_full.loc[
            train_city_mask
            & time_idx.between(6, 7)
        ].copy(),

        "test_spatial": df_full.loc[
            test_city_mask
            & time_idx.between(6, 7)
        ].copy()
    }

    # ==============================================
    # 8. Проверки выборок
    # ==============================================

    expected_counts = {
        "train_v1": 1768,
        "monitoring_v1": 990,
        "train_v2": 2758,
        "test_temporal": 1172,
        "test_spatial": 573
    }

    for name, data in datasets.items():

        assert len(data) == expected_counts[name]

        assert data["cluster_id"].is_unique

        print(
            f"{name}: {len(data)} строк"
        )

    train_ids = set(
        datasets["train_v2"]["cluster_id"]
    )

    for name in [
        "test_temporal",
        "test_spatial"
    ]:

        assert train_ids.isdisjoint(
            datasets[name]["cluster_id"]
        )

    assert set(
        datasets["train_v2"]["cell_id"]
    ).isdisjoint(
        datasets["test_spatial"]["cell_id"]
    )

    v1_ids = set(
        datasets["train_v1"]["cluster_id"]
    )

    monitoring_ids = set(
        datasets["monitoring_v1"]["cluster_id"]
    )

    assert v1_ids.isdisjoint(monitoring_ids)

    assert train_ids == v1_ids | monitoring_ids

    # ==============================================
    # 9. Сравнение с версионированными данными
    # ==============================================

    references = {
        "train_v2": "train.parquet",
        "test_temporal": "test_temporal.parquet",
        "test_spatial": "test_spatial.parquet"
    }

    comparisons = {}

    for name, filename in references.items():

        comparisons[name] = compare_with_versioned(
            datasets[name],
            filename
        )

    # ==============================================
    # 10. Сохранение результатов
    # ==============================================

    outputs = {}

    for name, data in datasets.items():

        outputs[name] = save_parquet(
            data,
            f"{name}.parquet"
        )

    manifest = {

        "run_id": RUN_ID,

        "status": "OK",

        "target": TARGET,

        "model": "catboost_c",

        "feature_count": len(MODEL_C_FEATURES),

        "data_version": "v2",

        "model_config_sha256": sha256(
            CONFIG_DIR / "models.json"
        ),

        "feature_config_sha256": sha256(
            CONFIG_DIR / "features.json"
        ),

        "geo_manifest_sha256": sha256(
            RUN_DIR / "geo_features_manifest.json"
        ),

        "reference_comparisons": comparisons,

        "outputs": outputs
    }

    temporary = manifest_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(manifest_path)

    print("BUILD DATASET: SUCCESS")


if __name__ == "__main__":

    main()
import sys
import json
import hashlib

from time import perf_counter
from sqlalchemy import text

import numpy as np
import pandas as pd

from prepare_data import (
    get_engine,
    NB_DIR,
    RUN_DIR,
    RUN_ID
)

sys.path.insert(0, str(NB_DIR))

from src.geo_features import (
    calculate_features,
    aggregate_cell_features,
    calculate_degurba
)


CONFIG_PATH = NB_DIR / "configs" / "geo_features.json"

# Отдельный кэш для каждого запуска DAG
CACHE_DIR = RUN_DIR / "geo_cache"


def save_parquet(data, filename):

    path = RUN_DIR / filename

    temporary = path.with_suffix(".tmp.parquet")

    data.to_parquet(temporary, index=False)

    temporary.replace(path)

    print(
        f"Сохранено: {filename}; "
        f"строк: {len(data)}; "
        f"столбцов: {len(data.columns)}",
        flush=True
    )

    return {
        "filename": filename,
        "rows": len(data),
        "columns": len(data.columns),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }


def validate_cell_features(
    data,
    expected_cells,
    expected_features
):

    assert data["cell_id"].is_unique

    assert set(data["cell_id"]) == expected_cells

    feature_columns = [
        c for c in data.columns
        if c != "cell_id"
    ]

    assert len(feature_columns) == expected_features

    values = data[feature_columns].to_numpy(
        dtype=float
    )

    assert np.isfinite(values).all()
    assert (values >= 0).all()

    print("Проверка признаков: OK", flush=True)


def main():

    start = perf_counter()

    manifest_path = (
        RUN_DIR / "geo_features_manifest.json"
    )

    manifest_path.unlink(missing_ok=True)

    # Проверяем результат предыдущей задачи
    prepare_path = RUN_DIR / "prepare_data.json"

    with open(prepare_path, encoding="utf-8") as f:
        prepare_manifest = json.load(f)

    assert prepare_manifest["status"] == "OK"
    assert prepare_manifest["run_id"] == RUN_ID

    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    engine = get_engine()

    outputs = {}

    try:

        # ==========================================
        # 1. Соответствие расчётных точек и ячеек
        # ==========================================

        cell_mapping = pd.read_sql(
            text("""
                SELECT cell_id, point_id
                FROM cian.cell_point_mapping
                ORDER BY cell_id, point_id
            """),
            engine
        )

        expected_cells = set(
            cell_mapping["cell_id"]
        )

        assert len(cell_mapping) == 5820
        assert len(expected_cells) == 1164

        assert (
            cell_mapping["point_id"].nunique()
            == 3087
        )

        assert (
            cell_mapping.groupby("cell_id")
            .size()
            .eq(5)
            .all()
        )

        print(
            "Расчётных точек:",
            cell_mapping["point_id"].nunique(),
            flush=True
        )

        print(
            "Пространственных ячеек:",
            len(expected_cells),
            flush=True
        )

        # ==========================================
        # 2. Геопризнаки OSM
        # ==========================================

        for year in [2024, 2025]:

            print("\n" + "=" * 70)
            print(f"РАСЧЁТ OSM {year}", flush=True)

            point_features = calculate_features(
                engine=engine,
                config=config,
                year=year,
                cache_dir=CACHE_DIR,
                force=False
            )

            assert len(point_features) == 24696

            cell_features = aggregate_cell_features(
                point_features,
                cell_mapping
            )

            validate_cell_features(
                cell_features,
                expected_cells,
                expected_features=224
            )

            outputs[f"osm_{year}"] = save_parquet(
                cell_features,
                f"cell_features_osm_{year}.parquet"
            )

        # ==========================================
        # 3. Население
        # ==========================================

        print("\n" + "=" * 70)
        print("РАСЧЁТ НАСЕЛЕНИЯ", flush=True)

        population_points = calculate_features(
            engine=engine,
            config=config,
            year=None,
            cache_dir=CACHE_DIR,
            force=False
        )

        assert len(population_points) == 24696

        population_cells = aggregate_cell_features(
            population_points,
            cell_mapping
        )

        validate_cell_features(
            population_cells,
            expected_cells,
            expected_features=8
        )

        outputs["population"] = save_parquet(
            population_cells,
            "cell_features_population.parquet"
        )

        # ==========================================
        # 4. DEGURBA
        # ==========================================

        print("\n" + "=" * 70)
        print("РАСЧЁТ DEGURBA", flush=True)

        degurba = calculate_degurba(engine)

        assert degurba["cell_id"].is_unique

        assert set(
            degurba["cell_id"]
        ) == expected_cells

        assert degurba[
            ["degurba_l1", "degurba_l2"]
        ].notna().all().all()

        assert not degurba[
            "match_type"
        ].eq("unmatched").any()

        outputs["degurba"] = save_parquet(
            degurba,
            "cell_features_degurba.parquet"
        )

    finally:

        engine.dispose()

    # ==============================================
    # 5. Результат выполнения задачи
    # ==============================================

    elapsed = perf_counter() - start

    manifest = {
        "run_id": RUN_ID,
        "status": "OK",
        "calculation_points": 3087,
        "cells": 1164,
        "osm_features_per_year": 224,
        "population_features": 8,
        "model_degurba_features": 1,
        "total_geo_features": 233,
        "elapsed_seconds": elapsed,
        "config_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes()
        ).hexdigest(),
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

    print("\n" + "=" * 70)
    print(f"Время расчёта: {elapsed:.2f} с")
    print("CALCULATE GEO FEATURES: SUCCESS")


if __name__ == "__main__":

    main()
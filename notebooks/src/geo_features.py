import re
import pandas as pd

from sqlalchemy import text, bindparam


def quote_identifier(name):
    """
    Проверка и экранирование SQL-идентификатора.
    """

    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
        raise ValueError(
            f"Недопустимый SQL-идентификатор: {name}"
        )

    return f'"{name}"'


def calculate_buffer_feature(
    engine,
    source_table,
    feature_name,
    aggregation="COUNT",
    value_column=None,
    filter_column=None,
    filter_values=None,
    point_id=None,
    radius_step=500,
    max_radius=4000
):
    """
    Расчёт геопризнаков в накопительных буферах.

    Parameters
    ----------
    engine:
        SQLAlchemy Engine.

    source_table : str
        Таблица источника в формате schema.table.

    feature_name : str
        Название рассчитываемого признака.

    aggregation : str
        Тип агрегации: COUNT или SUM.

    value_column : str, optional
        Числовой столбец для агрегации SUM.

    filter_column : str, optional
        Столбец для фильтрации объектов источника.

    filter_values : list, optional
        Допустимые значения столбца фильтрации.

    point_id : int, optional
        Идентификатор расчётной точки.
        Если None, рассчитываются все точки.

    radius_step : int
        Шаг между радиусами в метрах.

    max_radius : int
        Максимальный радиус в метрах.

    Returns
    -------
    pd.DataFrame
        Столбцы:
        point_id, radius_m, feature_name.
    """

    # ==================================================
    # 1. Проверка параметров
    # ==================================================

    aggregation = aggregation.upper()

    if aggregation not in ("COUNT", "SUM"):
        raise ValueError(
            "Допустимы только COUNT и SUM"
        )

    if aggregation == "SUM" and value_column is None:
        raise ValueError(
            "Для SUM необходимо указать value_column"
        )

    if (
        not isinstance(radius_step, int)
        or not isinstance(max_radius, int)
        or radius_step <= 0
        or max_radius <= 0
        or max_radius % radius_step != 0
    ):
        raise ValueError(
            "Некорректные параметры радиусов"
        )

    if source_table.count(".") != 1:
        raise ValueError(
            "source_table должен иметь формат schema.table"
        )

    if feature_name in ("point_id", "radius_m"):
        raise ValueError(
            "Название признака совпадает со служебным полем"
        )

    if filter_column is None and filter_values is not None:
        raise ValueError(
            "Необходимо указать filter_column"
        )

    # ==================================================
    # 2. Формирование имени таблицы
    # ==================================================

    schema, table = source_table.split(".")

    source_sql = (
        f"{quote_identifier(schema)}."
        f"{quote_identifier(table)}"
    )

    # ==================================================
    # 3. Определение агрегации
    # ==================================================

    if aggregation == "COUNT":
        value_sql = "1"

    else:
        value_sql = (
            f"s.{quote_identifier(value_column)}"
        )

    # ==================================================
    # 4. Параметры запроса
    # ==================================================

    params = {
        "point_id": point_id,
        "radius_step": radius_step,
        "max_radius": max_radius
    }

    # ==================================================
    # 5. Фильтрация источника
    # ==================================================

    filter_sql = ""

    if filter_column is not None:

        if isinstance(filter_values, str):
            filter_values = [filter_values]

        if filter_values is None or len(filter_values) == 0:
            raise ValueError(
                "Необходимо указать filter_values"
            )

        filter_sql = (
            f"AND s.{quote_identifier(filter_column)} "
            "IN :filter_values"
        )

        params["filter_values"] = list(filter_values)

    # ==================================================
    # 6. SQL-запрос
    # ==================================================

    query = f"""

    -- Выбор расчётных точек
    WITH target AS (
        SELECT
            point_id,
            geom
        FROM cian.calculation_points
        WHERE (
            CAST(:point_id AS bigint) IS NULL
            OR point_id = :point_id
        )
    ),

    -- Поиск объектов в максимальном радиусе
    -- и определение расстояния до них
    distances AS (
        SELECT
            t.point_id,

            ST_Distance(
                t.geom::geography,
                s.geom::geography
            ) AS distance_m,

            {value_sql} AS value

        FROM target AS t

        JOIN {source_sql} AS s
            ON ST_DWithin(
                t.geom::geography,
                s.geom::geography,
                :max_radius
            )
            {filter_sql}
    ),

    -- Распределение объектов по кольцам
    ring_values AS (
        SELECT
            point_id,

            LEAST(
                :max_radius,
                GREATEST(
                    1,
                    CEIL(
                        distance_m / :radius_step
                    )::integer
                ) * :radius_step
            ) AS radius_m,

            SUM(value) AS ring_value

        FROM distances

        GROUP BY 1, 2
    ),

    -- Формирование всех комбинаций точек и радиусов
    all_radii AS (
        SELECT
            t.point_id,
            r.radius_m

        FROM target AS t

        CROSS JOIN generate_series(
            :radius_step,
            :max_radius,
            :radius_step
        ) AS r(radius_m)
    )

    -- Накопительная агрегация
    SELECT
        a.point_id,
        a.radius_m,

        SUM(
            COALESCE(r.ring_value, 0)
        ) OVER (
            PARTITION BY a.point_id
            ORDER BY a.radius_m

            ROWS BETWEEN
                UNBOUNDED PRECEDING
                AND CURRENT ROW

        ) AS value

    FROM all_radii AS a

    LEFT JOIN ring_values AS r
        ON a.point_id = r.point_id
        AND a.radius_m = r.radius_m

    ORDER BY
        a.point_id,
        a.radius_m;
    """

    # ==================================================
    # 7. Подготовка запроса
    # ==================================================

    statement = text(query)

    if filter_column is not None:

        statement = statement.bindparams(
            bindparam(
                "filter_values",
                expanding=True
            )
        )

    # ==================================================
    # 8. Выполнение расчёта
    # ==================================================

    result = pd.read_sql(
        statement,
        engine,
        params=params
    )

    # ==================================================
    # 9. Формирование результата
    # ==================================================

    result = result.rename(
        columns={"value": feature_name}
    )

    return result

from time import perf_counter
from pathlib import Path
import hashlib
import json
import numpy as np


def validate_point_features(data, expected_index, feature_cols):
    indexed = data.set_index(["point_id", "radius_m"], verify_integrity=True).sort_index()
    if not indexed.index.equals(expected_index):
        raise ValueError("Неполный набор точек или радиусов")
    values = indexed[feature_cols]
    if not np.isfinite(values.to_numpy(dtype=float)).all() or (values < 0).any().any():
        raise ValueError("Некорректные значения геопризнаков")
    if (values.groupby(level="point_id").diff().fillna(0) < -1e-8).any().any():
        raise ValueError("Нарушена накопительная агрегация")
    return indexed


def calculate_features(engine, config, year=None, point_id=None, cache_dir=None, force=False):
    """Расчёт по конфигурации. Необязательный кэш каждого завершённого показателя.

    Источники считаются неизменными снимками. После изменения исходных данных
    необходимо передать force=True или очистить кэш.
    """
    step, maximum = config["radius_step"], config["max_radius"]
    features = config["static_features"] if year is None else config["osm_features"]
    schema = None if year is None else config["osm_schemas"][str(year)]
    points = pd.read_sql(text("""
        SELECT point_id, ST_AsEWKB(geom) AS geom_wkb
        FROM cian.calculation_points
        WHERE CAST(:point_id AS bigint) IS NULL OR point_id = :point_id
        ORDER BY point_id
    """), engine, params={"point_id": point_id})
    if points.empty:
        raise ValueError("Расчётные точки не найдены")
    expected = pd.MultiIndex.from_product(
        [points.point_id, range(step, maximum + 1, step)], names=["point_id", "radius_m"])
    names = [f["feature_name"] for f in features]
    if len(set(names)) != len(names):
        raise ValueError("Повторяющиеся имена признаков")
    point_hash = hashlib.sha256()
    for row in points.itertuples(index=False):
        point_hash.update(str(row.point_id).encode() + b":" + bytes(row.geom_wkb))
    database = pd.read_sql(text("SELECT current_database() AS db"), engine).iloc[0, 0]
    algorithm_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = pd.DataFrame(index=expected)
    total = perf_counter()
    print(f"Год: {year or 'static'}; точек: {len(points)}; показателей: {len(features)}", flush=True)
    for i, feature in enumerate(features, 1):
        start = perf_counter()
        name = feature["feature_name"]
        source = feature["source_table"] if schema is None else f"{schema}.{feature['source_layer']}"
        path = None
        if cache_dir is not None and point_id is None:
            signature = {"feature": feature, "source": source, "step": step, "maximum": maximum,
                         "points": point_hash.hexdigest(), "db": database, "algorithm": algorithm_hash}
            key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
            path = Path(cache_dir) / str(year or "static") / f"{name}_{key}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
        cached = path is not None and path.exists() and not force
        if cached:
            frame = pd.read_parquet(path)
            indexed = validate_point_features(frame, expected, [name])
        else:
            frame = calculate_buffer_feature(
                engine, source, name, aggregation=feature["aggregation"],
                value_column=feature.get("value_column"), filter_column=feature.get("filter_column"),
                filter_values=feature.get("filter_values"), point_id=point_id,
                radius_step=step, max_radius=maximum)
            indexed = validate_point_features(frame, expected, [name])
            if path is not None:
                tmp = path.with_suffix(".tmp.parquet")
                frame.to_parquet(tmp, index=False)
                tmp.replace(path)
        result[name] = indexed[name]
        print(f"[{i:02d}/{len(features)}] {name}: {perf_counter()-start:.2f} с" + (" (кэш)" if cached else ""), flush=True)
    print(f"Общее время: {perf_counter()-total:.2f} с", flush=True)
    return result.reset_index()


def aggregate_cell_features(point_features, cell_mapping):
    """Среднее по пяти точкам, затем pivot в одну строку на ячейку."""
    features = [c for c in point_features if c not in ("point_id", "radius_m")]
    if point_features.duplicated(["point_id", "radius_m"]).any():
        raise ValueError("Дубли результатов")
    mapping = cell_mapping[["cell_id", "point_id"]]
    if mapping.duplicated().any() or not mapping.groupby("cell_id").size().eq(5).all():
        raise ValueError("Некорректное соответствие ячеек и точек")
    merged = mapping.merge(point_features, on="point_id", how="left")
    if merged[["radius_m"] + features].isna().any().any():
        raise ValueError("Потеряны результаты точек")
    counts = merged.groupby(["cell_id", "radius_m"]).size()
    if not counts.eq(5).all() or len(counts) != mapping.cell_id.nunique() * point_features.radius_m.nunique():
        raise ValueError("Неполный набор пяти точек для каждого радиуса")
    wide = merged.groupby(["cell_id", "radius_m"])[features].mean().unstack("radius_m")
    wide.columns = [f"{name}_{int(radius)}m" for name, radius in wide.columns]
    return wide.reset_index()


def calculate_degurba(engine):
    """Класс центроида; иначе ближайший полигон (сферический KNN)."""
    return pd.read_sql(text("""
        WITH targets AS (SELECT cell_id, ST_Centroid(geom) AS geom FROM cian.cells)
        SELECT t.cell_id, COALESCE(h.id, k.id) AS degurba_id,
               CASE WHEN h.id IS NOT NULL THEN h.l1_class ELSE k.l1_class END AS degurba_l1,
               CASE WHEN h.id IS NOT NULL THEN h.l2_class ELSE k.l2_class END AS degurba_l2,
               CASE WHEN h.id IS NOT NULL THEN 'intersection' WHEN k.id IS NOT NULL THEN 'nearest' ELSE 'unmatched' END AS match_type,
               CASE WHEN h.id IS NOT NULL THEN 0 ELSE k.distance_m END AS distance_m
        FROM targets t
        LEFT JOIN LATERAL (
            SELECT id, l1_class, l2_class FROM demography.degurba_2021 d
            WHERE ST_Covers(d.geom, t.geom) ORDER BY id LIMIT 1
        ) h ON TRUE
        LEFT JOIN LATERAL (
            SELECT id, l1_class, l2_class, ST_Distance(d.geom::geography, t.geom::geography, false) AS distance_m
            FROM demography.degurba_2021 d WHERE h.id IS NULL
            ORDER BY d.geom::geography <-> t.geom::geography LIMIT 1
        ) k ON TRUE ORDER BY t.cell_id
    """), engine)


def save_feature_table(engine, data, table, keys):
    """Атомарная перезапись только производных таблиц признаков."""
    if not table.startswith(("point_features_", "cell_features_")):
        raise ValueError("Недопустимая выходная таблица")
    table_sql = quote_identifier(table)
    keys_sql = ", ".join(quote_identifier(k) for k in keys)
    with engine.begin() as conn:
        data.to_sql(table, conn, schema="cian", if_exists="replace", index=False, chunksize=500)
        conn.execute(text(f"ALTER TABLE cian.{table_sql} ADD PRIMARY KEY ({keys_sql})"))
        conn.execute(text(f"ANALYZE cian.{table_sql}"))
    print(f"cian.{table}: {len(data)} строк")

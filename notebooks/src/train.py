from catboost import CatBoostRegressor


def prepare_features(data, model_config):

    features = model_config["features"]

    cat_features = model_config.get(
        "cat_features", []
    )

    X = data[features].copy()

    for col in cat_features:

        X[col] = (
            X[col]
            .astype("string")
            .fillna("unknown")
            .astype(str)
        )

    return X


def train_catboost(
    data,
    target,
    model_config,
    params
):

    X = prepare_features(
        data,
        model_config
    )

    y = data[target]

    model = CatBoostRegressor(
        **params,
        cat_features=model_config.get(
            "cat_features", []
        )
    )

    model.fit(X, y)

    return model
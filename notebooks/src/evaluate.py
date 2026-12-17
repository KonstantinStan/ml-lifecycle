import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "mape": float(
            mean_absolute_percentage_error(y_true, y_pred) * 100
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
        "mean_error": float(
            np.mean(y_pred - y_true)
        )
    }
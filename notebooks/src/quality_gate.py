import math


def check_quality_gate(
    candidate,
    reference,
    baseline,
    config
):

    values = [
        candidate["mae"],
        candidate["mape"],
        reference["mae"],
        baseline["mae"]
    ]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid quality metrics")

    if reference["mae"] <= 0 or baseline["mae"] <= 0:
        raise ValueError("Reference MAE must be positive")

    mae_growth = (
        candidate["mae"] / reference["mae"] - 1
    ) * 100

    baseline_improvement = (
        1 - candidate["mae"] / baseline["mae"]
    ) * 100

    checks = {
        "mae_vs_v1": bool(
            mae_growth
            <= config["max_mae_growth_vs_v1_pct"]
        ),

        "mae_vs_baseline": bool(
            baseline_improvement
            >= config["min_mae_improvement_vs_baseline_pct"]
        ),

        "mape_threshold": bool(
            candidate["mape"]
            <= config["max_mape_pct"]
        )
    }

    passed = all(checks.values())

    return {
        "passed": passed,
        "status": "PASS" if passed else "BLOCKED",
        "mae_growth_vs_v1_pct": float(mae_growth),
        "mae_improvement_vs_baseline_pct": float(
            baseline_improvement
        ),
        "mape_pct": float(candidate["mape"]),
        "checks": checks
    }
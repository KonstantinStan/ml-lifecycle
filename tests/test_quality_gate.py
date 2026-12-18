import json
import sys

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "notebooks")
)

from src.quality_gate import check_quality_gate


CONFIG = json.loads(
    (ROOT / "notebooks/configs/quality_gate.json").read_text(
        encoding="utf-8"
    )
)


def test_quality_gate_pass():

    result = check_quality_gate(
        candidate={"mae": 80, "mape": 10},
        reference={"mae": 100},
        baseline={"mae": 200},
        config=CONFIG
    )

    assert result["passed"] is True
    assert result["status"] == "PASS"


@pytest.mark.parametrize(
    "candidate, reference, baseline, failed_check",
    [
        (
            {"mae": 110, "mape": 10},
            {"mae": 100},
            {"mae": 200},
            "mae_vs_v1"
        ),
        (
            {"mae": 85, "mape": 10},
            {"mae": 100},
            {"mae": 100},
            "mae_vs_baseline"
        ),
        (
            {"mae": 80, "mape": 16},
            {"mae": 100},
            {"mae": 200},
            "mape_threshold"
        )
    ]
)
def test_quality_gate_blocked(
    candidate,
    reference,
    baseline,
    failed_check
):

    result = check_quality_gate(
        candidate,
        reference,
        baseline,
        CONFIG
    )

    assert result["passed"] is False
    assert result["status"] == "BLOCKED"
    assert result["checks"][failed_check] is False


@pytest.mark.parametrize(
    "candidate, reference, baseline",
    [
        (
            {"mae": float("nan"), "mape": 10},
            {"mae": 100},
            {"mae": 200}
        ),
        (
            {"mae": 80, "mape": 10},
            {"mae": 0},
            {"mae": 200}
        ),
        (
            {"mae": 80, "mape": 10},
            {"mae": 100},
            {"mae": 0}
        )
    ]
)
def test_quality_gate_invalid_metrics(
    candidate,
    reference,
    baseline
):

    with pytest.raises(ValueError):

        check_quality_gate(
            candidate,
            reference,
            baseline,
            CONFIG
        )
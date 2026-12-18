import json
import time
import argparse

from pathlib import Path

import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://localhost:8001"
    )

    args = parser.parse_args()

    cases = [
        json.loads(line)
        for line in (
            ROOT / "tests/eval_cases.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    passed = 0

    latencies = []

    with requests.Session() as session:

        for case in cases:

            started = time.perf_counter()

            response = session.post(
                f"{args.url}/predict",
                json=case["request"],
                timeout=30
            )

            duration_ms = (
                time.perf_counter() - started
            ) * 1000

            checks = {
                "http_status": (
                    response.status_code
                    == case["expected_status"]
                ),

                "request_id": bool(
                    response.headers.get("X-Request-ID")
                )
            }

            if (
                response.status_code == 200
                and case["expected_status"] == 200
            ):

                result = response.json()

                checks["model_version"] = (
                    result["model_version"]
                    == case["model_version"]
                )

                checks["prediction"] = (
                    abs(
                        result["prediction"]
                        - case["expected_prediction"]
                    ) <= 0.02
                )

                latencies.append(duration_ms)

            success = all(checks.values())

            passed += int(success)

            print(
                f'{case["case_id"]:30s} | '
                f'HTTP {response.status_code} | '
                f'{duration_ms:8.2f} ms | '
                f'{"PASS" if success else "FAIL"}'
            )

            if not success:

                print("Checks:", checks)
                print("Response:", response.text)

    print("=" * 70)

    print(f"Пройдено: {passed}/{len(cases)}")

    if latencies:

        print(
            "Mean latency:",
            round(float(np.mean(latencies)), 2),
            "ms"
        )

        print(
            "P50 latency:",
            round(float(np.percentile(latencies, 50)), 2),
            "ms"
        )

        print(
            "P95 latency:",
            round(float(np.percentile(latencies, 95)), 2),
            "ms"
        )

    if passed != len(cases):

        raise SystemExit(1)

    print("ALL API CHECKS: SUCCESS")


if __name__ == "__main__":

    main()
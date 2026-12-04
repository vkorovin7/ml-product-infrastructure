"""Recompute CIFAR-10 test metrics through the public HTTP prediction API."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import httpx
import numpy as np
import yaml

from ml_product_infrastructure.serving_data import ensure_test_dataset
from ml_product_infrastructure.settings import load_env
from ml_product_infrastructure.storage import bucket_name, s3_client


def _macro_f1(labels: list[int], predictions: list[int]) -> float:
    matrix = np.zeros((10, 10), dtype=np.int64)
    for label, prediction in zip(labels, predictions, strict=True):
        matrix[label, prediction] += 1
    scores = []
    for label in range(10):
        true_positive = int(matrix[label, label])
        false_positive = int(matrix[:, label].sum()) - true_positive
        false_negative = int(matrix[label, :].sum()) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores))


def verify(
    config_path: Path,
    api_url: str,
    loss_tolerance: float,
    accuracy_tolerance: float,
    macro_f1_tolerance: float,
) -> list[dict[str, float | str]]:
    load_env()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root, annotation = ensure_test_dataset(str(config["data"]["s3_prefix"]))
    prefix = f"models/{config['model']['experiment_name']}/{config['model']['run_name']}/"
    response = s3_client().get_object(Bucket=bucket_name(), Key=prefix + "metrics.json")
    expected = json.loads(response["Body"].read())["test"]

    labels: list[int] = []
    predictions: list[int] = []
    per_sample_losses: list[float] = []
    with httpx.Client(timeout=30.0, trust_env=False) as client:
        for index, record in enumerate(annotation["images"], start=1):
            image_path = root / record["file_name"]
            with image_path.open("rb") as image:
                result = client.post(
                    f"{api_url.rstrip('/')}/predict",
                    files={"file": (image_path.name, image, "image/png")},
                )
            result.raise_for_status()
            prediction = result.json()
            probabilities = np.asarray(prediction["probabilities"], dtype=np.float64)
            if probabilities.shape != (10,) or not np.isfinite(probabilities).all():
                raise ValueError(f"Invalid probability vector at test sample {index}")
            label = int(record["label"])
            predicted_class = int(prediction["class_id"])
            labels.append(label)
            predictions.append(predicted_class)
            per_sample_losses.append(-math.log(max(float(probabilities[label]), 1e-15)))
            if index % 1000 == 0:
                print(f"Verified {index}/{len(annotation['images'])} test images", flush=True)

    measured = {
        "loss": float(np.mean(per_sample_losses)),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "macro_f1": _macro_f1(labels, predictions),
    }
    tolerances = {
        "loss": loss_tolerance,
        "accuracy": accuracy_tolerance,
        "macro_f1": macro_f1_tolerance,
    }
    rows: list[dict[str, float | str]] = []
    print("Metric       Training    Serving     Difference  Tolerance")
    for metric, tolerance in tolerances.items():
        training_value = float(expected[metric])
        serving_value = measured[metric]
        difference = abs(training_value - serving_value)
        rows.append(
            {
                "metric": metric,
                "training": training_value,
                "serving": serving_value,
                "difference": difference,
                "tolerance": tolerance,
            }
        )
        print(
            f"{metric:<12} {training_value:>9.6f}  {serving_value:>9.6f}  "
            f"{difference:>10.6f}  {tolerance:.6f}"
        )
        if difference > tolerance:
            raise SystemExit(
                f"{metric} difference {difference:.6g} exceeds tolerance {tolerance:.6g}"
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serving.yaml"))
    parser.add_argument("--api-url", default="http://localhost:8080")
    parser.add_argument("--loss-tolerance", type=float, default=0.001)
    parser.add_argument("--accuracy-tolerance", type=float, default=0.001)
    parser.add_argument("--macro-f1-tolerance", type=float, default=0.001)
    args = parser.parse_args()
    verify(
        args.config,
        args.api_url,
        args.loss_tolerance,
        args.accuracy_tolerance,
        args.macro_f1_tolerance,
    )


if __name__ == "__main__":
    main()

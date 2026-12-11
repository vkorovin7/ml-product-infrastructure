"""Download five distinct CIFAR-10 test images for the Gradio demo examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import yaml

from ml_product_infrastructure.settings import load_env
from ml_product_infrastructure.storage import bucket_name, s3_client


def prepare_examples(config_path: Path) -> Path:
    """Select one test image per class and cache it in the serving artifacts directory."""
    load_env()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    prefix = str(config["data"]["s3_prefix"]).strip("/")
    bucket = bucket_name()
    client = s3_client()
    annotation_response = client.get_object(Bucket=bucket, Key=f"{prefix}/annotations/test.json")
    annotation = cast(dict[str, Any], json.loads(annotation_response["Body"].read()))
    class_names = [str(name) for name in annotation["classes"]]
    selected: dict[int, dict[str, Any]] = {}
    for record in annotation["images"]:
        label = int(record["label"])
        if label not in selected:
            selected[label] = record
        if len(selected) == min(5, len(class_names)):
            break
    if len(selected) < min(5, len(class_names)):
        raise ValueError("The CIFAR-10 test annotation does not contain five distinct classes")

    serving_root = Path(str(config["model"]["repository"])).resolve().parent
    examples_dir = serving_root / "demo_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str | int]] = []
    for label, record in selected.items():
        source_name = Path(str(record["file_name"])).name
        target_name = f"class-{label}-{source_name}"
        target = examples_dir / target_name
        if not target.is_file():
            response = client.get_object(
                Bucket=bucket,
                Key=f"{prefix}/{str(record['file_name']).lstrip('/')}",
            )
            target.write_bytes(response["Body"].read())
        manifest.append(
            {
                "label": label,
                "class_name": class_names[label],
                "file_name": target_name,
            }
        )

    manifest_path = serving_root / "demo_examples.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(manifest)} CIFAR-10 examples in {examples_dir}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serving.yaml"))
    args = parser.parse_args()
    prepare_examples(args.config)


if __name__ == "__main__":
    main()

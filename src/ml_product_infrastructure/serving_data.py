"""Download and cache the test files needed by serving verification and load tests."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ml_product_infrastructure.storage import bucket_name, s3_client


def _download_object(client: Any, bucket: str, key: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    response = client.get_object(Bucket=bucket, Key=key)
    with temporary.open("wb") as stream:
        for chunk in iter(lambda: response["Body"].read(1024 * 1024), b""):
            stream.write(chunk)
    temporary.replace(target)


def ensure_test_dataset(s3_prefix: str) -> tuple[Path, dict[str, Any]]:
    """Return a local test split after downloading missing metadata and PNGs from S3."""
    normalized_prefix = s3_prefix.strip("/")
    root = Path(os.getenv("DATA_DIR", "data")) / normalized_prefix
    bucket = bucket_name()
    client = s3_client()
    annotation_path = root / "annotations" / "test.json"
    if not annotation_path.is_file():
        annotation_key = f"{normalized_prefix}/annotations/test.json"
        _download_object(client, bucket, annotation_key, annotation_path)
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))

    stats_path = root / "stats.json"
    if not stats_path.is_file():
        _download_object(client, bucket, f"{normalized_prefix}/stats.json", stats_path)

    pending = {
        record["file_name"]
        for record in annotation["images"]
        if not (root / record["file_name"]).is_file()
    }
    with ThreadPoolExecutor(max_workers=24) as executor:
        futures = [
            executor.submit(
                _download_object,
                client,
                bucket,
                f"{normalized_prefix}/{name}",
                root / name,
            )
            for name in sorted(pending)
        ]
        for index, future in enumerate(futures, start=1):
            future.result()
            if index % 1000 == 0 or index == len(futures):
                print(f"Cached {index}/{len(futures)} test images", flush=True)
    return root, annotation

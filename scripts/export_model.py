"""Download the selected model from S3 and create an ONNX Triton model repository."""

from __future__ import annotations

import argparse
import json
import shutil
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

from ml_product_infrastructure.settings import load_env
from ml_product_infrastructure.storage import bucket_name, s3_client
from ml_product_infrastructure.train import _build_model


def _read_s3_json(client: Any, bucket: str, key: str) -> dict[str, Any]:
    response = client.get_object(Bucket=bucket, Key=key)
    return cast(dict[str, Any], json.loads(response["Body"].read()))


def _read_s3_yaml(client: Any, bucket: str, key: str) -> dict[str, Any]:
    response = client.get_object(Bucket=bucket, Key=key)
    return cast(dict[str, Any], yaml.safe_load(response["Body"].read()))


def export_model(config_path: Path, repository_override: Path | None = None) -> Path:
    """Export the run named by the YAML config and return the generated model path."""
    load_env()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = config["model"]
    data_config = config["data"]
    bucket = bucket_name()
    client = s3_client()
    model_prefix = (
        f"models/{model_config['experiment_name']}/{model_config['run_name']}/".strip("/") + "/"
    )
    checkpoint_key = model_prefix + "model.pt"
    metadata = _read_s3_yaml(client, bucket, model_prefix + "config.yaml")
    checkpoint = client.get_object(Bucket=bucket, Key=checkpoint_key)["Body"].read()

    model = _build_model(str(metadata["model"]["type"]), metadata["model"].get("params", {}))
    state = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    configured_repository = repository_override or Path(str(model_config["repository"]))
    repository = configured_repository.resolve()
    model_name = str(model_config["name"])
    model_version = str(model_config["version"])
    model_dir = repository / model_name / model_version
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = model_dir / "model.onnx"

    sample = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
    torch.onnx.export(
        model,
        (sample,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        external_data=False,
        dynamo=False,
    )
    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph)
    if not graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param:
        raise ValueError("Exported ONNX input does not have a dynamic batch dimension")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed=42)
    for batch_size in (1, 2, 7):
        sample_array = rng.normal(size=(batch_size, 3, 32, 32)).astype(np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(sample_array)).numpy()
        actual = session.run(["logits"], {"input": sample_array})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    template = Path(__file__).resolve().parents[1] / "configs" / "triton" / "config.pbtxt.tmpl"
    triton_config = config["triton"]
    text = template.read_text(encoding="utf-8")
    replacements = {
        "{{MODEL_NAME}}": model_name,
        "{{MAX_BATCH_SIZE}}": str(int(triton_config["max_batch_size"])),
        "{{INSTANCE_COUNT}}": str(int(triton_config["instance_count"])),
        "{{DYNAMIC_BATCHING_DELAY_US}}": str(int(triton_config["dynamic_batching_delay_us"])),
    }
    for key, value in replacements.items():
        text = text.replace(key, value)
    destination_config = repository / model_name / "config.pbtxt"
    destination_config.write_text(text, encoding="utf-8")

    serving_assets = repository.parent
    serving_assets.mkdir(parents=True, exist_ok=True)
    stats = _read_s3_json(client, bucket, f"{data_config['s3_prefix'].strip('/')}/stats.json")
    test_annotation = _read_s3_json(
        client, bucket, f"{data_config['s3_prefix'].strip('/')}/annotations/test.json"
    )
    (serving_assets / "stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    (serving_assets / "class_names.json").write_text(
        json.dumps(test_annotation["classes"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(config_path, serving_assets / "serving.yaml")
    print(f"Exported s3://{bucket}/{checkpoint_key} to {onnx_path}")
    print(f"Generated Triton config: {destination_config}")
    print("ONNX Runtime parity passed for dynamic batch sizes 1, 2, and 7")
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serving.yaml"))
    parser.add_argument("--model-repository", type=Path)
    args = parser.parse_args()
    export_model(args.config, args.model_repository)


if __name__ == "__main__":
    main()

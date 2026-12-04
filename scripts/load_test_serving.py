"""Benchmark the HTTP wrapper with sequential request loops at several worker counts."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from ml_product_infrastructure.serving_data import ensure_test_dataset
from ml_product_infrastructure.settings import load_env


def _send_requests(
    client: httpx.Client,
    paths: list[Path],
    workers: int,
    worker_id: int,
    phase: str,
    api_url: str,
    first_request_id: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for offset, path in enumerate(paths):
        content = path.read_bytes()
        started = time.perf_counter()
        try:
            response = client.post(
                f"{api_url.rstrip('/')}/predict",
                files={"file": (path.name, content, "image/png")},
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            success = response.status_code == 200
            status = response.status_code
        except httpx.HTTPError:
            elapsed_ms = (time.perf_counter() - started) * 1000
            success = False
            status = 0
        rows.append(
            {
                "workers": workers,
                "phase": phase,
                "worker_id": worker_id,
                "request_id": first_request_id + offset,
                "latency_ms": elapsed_ms,
                "success": success,
                "status_code": status,
            }
        )
    return rows


def _chunks(total: int, workers: int) -> list[int]:
    base, remainder = divmod(total, workers)
    return [base + (1 if index < remainder else 0) for index in range(workers)]


def _conclusion(rows: list[dict[str, float | int]]) -> list[str]:
    ordered = sorted(rows, key=lambda row: int(row["workers"]))
    peak = max(ordered, key=lambda row: float(row["rps"]))
    low = ordered[0]
    high = ordered[-1]
    final_ratio = float(high["rps"]) / max(float(peak["rps"]), 1e-9)
    if final_ratio >= 0.9:
        saturation = "RPS практически перестал расти к верхнему числу workers"
    elif float(high["rps"]) < float(peak["rps"]):
        saturation = (
            f"Максимум RPS достигнут при {int(peak['workers'])} workers, "
            "затем пропускная способность снизилась"
        )
    else:
        saturation = (
            f"максимум RPS в измеренном диапазоне получен при {int(peak['workers'])} workers"
        )
    return [
        (
            f"При переходе от {int(low['workers'])} к {int(high['workers'])} workers "
            f"RPS изменился с {float(low['rps']):.2f} до {float(high['rps']):.2f}."
        ),
        (
            f"Медиана задержки изменилась с {float(low['median_ms']):.2f} до "
            f"{float(high['median_ms']):.2f} мс, p95 — с {float(low['p95_ms']):.2f} "
            f"до {float(high['p95_ms']):.2f} мс."
        ),
        (
            f"{saturation}; плато ожидаемо при насыщении CPU, очереди Triton или "
            "затрат на HTTP/JSON-препроцессинг."
        ),
        (
            "Динамическое пакетирование может повышать утилизацию при параллельных "
            "запросах, но ограничивается двумя CPU-инстансами модели и общими "
            "ресурсами клиента и сервиса."
        ),
    ]


def run_load_test(
    config_path: Path,
    api_url: str,
    workers: list[int],
    requests: int,
    warmup_per_worker: int,
    seed: int,
    csv_path: Path,
    report_path: Path,
) -> list[dict[str, float | int]]:
    load_env()
    if requests < 1000:
        raise ValueError("--requests must be at least 1000 for every worker setting")
    if not workers or any(value < 1 for value in workers):
        raise ValueError("--workers must contain positive integers")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root, annotation = ensure_test_dataset(str(config["data"]["s3_prefix"]))
    image_paths = [root / record["file_name"] for record in annotation["images"]]
    rng = random.Random(seed)
    all_raw: list[dict[str, Any]] = []
    summary: list[dict[str, float | int]] = []
    request_sequence = 0

    for worker_count in workers:
        counts = _chunks(requests, worker_count)
        clients = [httpx.Client(timeout=30.0, trust_env=False) for _ in range(worker_count)]
        try:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                warmup_paths = [
                    [rng.choice(image_paths) for _ in range(warmup_per_worker)]
                    for _ in range(worker_count)
                ]
                warmup_futures = [
                    executor.submit(
                        _send_requests,
                        clients[index],
                        warmup_paths[index],
                        worker_count,
                        index,
                        "warmup",
                        api_url,
                        request_sequence + index * warmup_per_worker,
                    )
                    for index in range(worker_count)
                ]
                for future in warmup_futures:
                    all_raw.extend(future.result())
                request_sequence += worker_count * warmup_per_worker

                measured_paths = [
                    [rng.choice(image_paths) for _ in range(count)] for count in counts
                ]
                started = time.perf_counter()
                measured_futures = [
                    executor.submit(
                        _send_requests,
                        clients[index],
                        measured_paths[index],
                        worker_count,
                        index,
                        "measured",
                        api_url,
                        request_sequence + sum(counts[:index]),
                    )
                    for index in range(worker_count)
                ]
                measured_rows = [row for future in measured_futures for row in future.result()]
                elapsed = time.perf_counter() - started
                all_raw.extend(measured_rows)
                request_sequence += requests
        finally:
            for client in clients:
                client.close()

        latencies = [float(row["latency_ms"]) for row in measured_rows]
        successes = sum(bool(row["success"]) for row in measured_rows)
        summary.append(
            {
                "workers": worker_count,
                "requests": len(measured_rows),
                "errors": len(measured_rows) - successes,
                "rps": successes / elapsed if elapsed else 0.0,
                "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
                "median_ms": statistics.median(latencies) if latencies else 0.0,
                "p90_ms": float(np.percentile(latencies, 90)) if latencies else 0.0,
                "p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "workers",
                "phase",
                "worker_id",
                "request_id",
                "latency_ms",
                "success",
                "status_code",
            ],
        )
        writer.writeheader()
        writer.writerows(all_raw)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    system = (
        f"{platform.processor() or platform.machine()}, "
        f"{os.cpu_count() or 'unknown'} logical CPUs; "
        f"{platform.platform()}"
    )
    triton = config["triton"]
    table = [
        "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | p90, мс | p95, мс |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        table.append(
            f"| {int(row['workers'])} | {int(row['requests'])} | {int(row['errors'])} | "
            f"{float(row['rps']):.2f} | {float(row['mean_ms']):.2f} | "
            f"{float(row['median_ms']):.2f} | {float(row['p90_ms']):.2f} | "
            f"{float(row['p95_ms']):.2f} |"
        )
    conclusions = _conclusion(summary)
    report = [
        "# Triton load test",
        "",
        "## Результаты",
        "",
        *table,
        "",
        "## Условия",
        "",
        f"- CPU / ОС: {system}.",
        "- Клиент и сервис запущены на одной физической машине; клиент работает на "
        "Windows, контейнеры — в Docker Desktop Linux/amd64.",
        (
            f"- Triton: `{triton['image']}`; model instances: "
            f"{int(triton['instance_count'])}; dynamic batching delay: "
            f"{int(triton['dynamic_batching_delay_us'])} мкс; "
            f"max batch: {int(triton['max_batch_size'])}."
        ),
        (
            f"- Данные: CIFAR-10 test, seed={seed}; для каждой конфигурации "
            f"выполнено по {warmup_per_worker} warmup-запросов на worker и "
            f"{requests} измеряемых запросов."
        ),
        f"- Сырые замеры: `{csv_path.as_posix()}`.",
        "",
        "## Выводы",
        "",
        *[f"- {sentence}" for sentence in conclusions],
        "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serving.yaml"))
    parser.add_argument("--api-url", default="http://localhost:8080")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup-per-worker", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, default=Path("reports/load_test.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/load_test.md"))
    args = parser.parse_args()
    run_load_test(
        args.config,
        args.api_url,
        args.workers,
        args.requests,
        args.warmup_per_worker,
        args.seed,
        args.csv,
        args.report,
    )


if __name__ == "__main__":
    main()

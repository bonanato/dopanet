import argparse
import csv
import importlib.util
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from dopenet.experiments import train_binary


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    output: Path
    transports: tuple[str, ...] = ("in-memory",)
    shard_counts: tuple[int, ...] = (train_binary.DEFAULT_SHARD_COUNT,)
    epochs: int = train_binary.DEFAULT_EPOCHS
    max_iterations: int = train_binary.DEFAULT_MAX_ITERATIONS
    seeds: tuple[int, ...] = (train_binary.DEFAULT_SPLIT_SEED,)
    config_path: Path | None = None


def main(*, benchmark_config: BenchmarkConfig | None = None) -> None:
    config = benchmark_config or _parse_args()
    results = run_benchmark(config)
    write_benchmark_results(config.output, results)
    print(f"wrote_rows={len(results)} output={config.output}")


def run_benchmark(benchmark_config: BenchmarkConfig) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    _validate_requested_transports(benchmark_config.transports)
    for transport in benchmark_config.transports:
        for shard_count in benchmark_config.shard_counts:
            for seed in benchmark_config.seeds:
                experiment_config = train_binary.ExperimentConfig(
                    transport=transport,
                    max_iterations=benchmark_config.max_iterations,
                    epochs=benchmark_config.epochs,
                    shard_count=shard_count,
                    seed=seed,
                    config_path=benchmark_config.config_path,
                )
                started_at = time.perf_counter()
                experiment_result = train_binary.run_experiment(experiment_config)
                elapsed_seconds = time.perf_counter() - started_at
                total_spikes = int(experiment_result.metrics["total_spikes"])
                results.append(
                    {
                        "transport": transport,
                        "shard_count": shard_count,
                        "seed": seed,
                        "epochs": benchmark_config.epochs,
                        "max_iterations": benchmark_config.max_iterations,
                        "elapsed_seconds": elapsed_seconds,
                        "total_samples": experiment_result.metrics["total_samples"],
                        "total_spikes": total_spikes,
                        "spikes_per_second": (
                            total_spikes / elapsed_seconds
                            if elapsed_seconds > 0
                            else 0.0
                        ),
                        "selected_evaluation_accuracy": experiment_result.metrics[
                            "selected_evaluation_accuracy"
                        ],
                        "selected_epoch_index": experiment_result.metrics[
                            "selected_epoch_index"
                        ],
                    }
                )
    return results


def write_benchmark_results(
    output_path: Path,
    results: list[dict[str, object]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "transport",
        "shard_count",
        "seed",
        "epochs",
        "max_iterations",
        "elapsed_seconds",
        "total_samples",
        "total_spikes",
        "spikes_per_second",
        "selected_evaluation_accuracy",
        "selected_epoch_index",
    ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def _validate_requested_transports(transports: tuple[str, ...]) -> None:
    if "nats" not in transports:
        return
    if importlib.util.find_spec("nats") is None:
        raise RuntimeError("nats-py is required for NATS benchmarks")
    if shutil.which("nats-server") is None:
        raise RuntimeError("nats-server is required for NATS benchmarks")


def _parse_args() -> BenchmarkConfig:
    parser = argparse.ArgumentParser(
        description="Benchmark DopaNet transport runtime and throughput"
    )
    parser.add_argument("--transports", default="in-memory")
    parser.add_argument("--shard-counts", required=True)
    parser.add_argument("--epochs", type=int, default=train_binary.DEFAULT_EPOCHS)
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=train_binary.DEFAULT_MAX_ITERATIONS,
    )
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    try:
        return BenchmarkConfig(
            output=args.output,
            transports=_parse_transport_list(args.transports),
            shard_counts=_parse_int_list(args.shard_counts, "shard counts"),
            epochs=args.epochs,
            max_iterations=args.max_iterations,
            seeds=_parse_int_list(args.seeds, "seeds"),
            config_path=args.config,
        )
    except ValueError as error:
        parser.error(str(error))


def _parse_transport_list(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("transports must be a comma-separated list")
    transports = tuple(parts)
    invalid = [
        transport
        for transport in transports
        if transport not in train_binary.TRANSPORT_CHOICES
    ]
    if invalid:
        raise ValueError(
            "transports must be chosen from "
            + ", ".join(train_binary.TRANSPORT_CHOICES)
        )
    return transports


def _parse_int_list(value: str, field_name: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{field_name} must be a comma-separated list of integers")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(
            f"{field_name} must be a comma-separated list of integers"
        ) from error


if __name__ == "__main__":
    main()

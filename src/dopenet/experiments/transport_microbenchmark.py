import argparse
import csv
import importlib.util
import math
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dopenet.app.worker import RoutedSpike
from dopenet.transport.in_memory import InMemoryTransport
from dopenet.transport.nats import NatsTransport

TRANSPORT_CHOICES = ("in-memory", "nats")
DEFAULT_LATENCY_PROBES = 100
DEFAULT_SPIKES_PER_WORKER = 1000


@dataclass(slots=True)
class MicrobenchmarkConfig:
    transports: tuple[str, ...]
    shard_counts: tuple[int, ...]
    seeds: tuple[int, ...]
    latency_probes: int = DEFAULT_LATENCY_PROBES
    spikes_per_worker: int = DEFAULT_SPIKES_PER_WORKER
    output_csv: Path | None = None
    config_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.transports:
            raise ValueError("transports must not be empty")
        invalid_transports = [
            transport
            for transport in self.transports
            if transport not in TRANSPORT_CHOICES
        ]
        if invalid_transports:
            raise ValueError(
                "transports must be chosen from " + ", ".join(TRANSPORT_CHOICES)
            )
        if not self.shard_counts or any(shard_count <= 0 for shard_count in self.shard_counts):
            raise ValueError("shard_counts must contain only positive integers")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if self.latency_probes <= 0:
            raise ValueError("latency_probes must be greater than 0")
        if self.spikes_per_worker <= 0:
            raise ValueError("spikes_per_worker must be greater than 0")
        self.transports = tuple(dict.fromkeys(self.transports))
        self.shard_counts = tuple(dict.fromkeys(self.shard_counts))
        self.seeds = tuple(dict.fromkeys(self.seeds))


def main(*, microbenchmark_config: MicrobenchmarkConfig | None = None) -> None:
    config = microbenchmark_config or _parse_args()
    rows = run_microbenchmark(config)
    if config.output_csv is not None:
        write_results_csv(config.output_csv, rows)
        print(f"wrote_rows={len(rows)} output={config.output_csv}")
        return
    print(f"rows={len(rows)}")


def run_microbenchmark(microbenchmark_config: MicrobenchmarkConfig) -> list[dict[str, object]]:
    _validate_requested_transports(microbenchmark_config.transports)
    rows: list[dict[str, object]] = []

    with _managed_nats_server(microbenchmark_config) as nats_url:
        for transport_name in microbenchmark_config.transports:
            for shard_count in microbenchmark_config.shard_counts:
                worker_ids = _build_worker_ids(shard_count)
                for seed in microbenchmark_config.seeds:
                    rows.append(
                        _run_single_benchmark(
                            transport_name=transport_name,
                            worker_ids=worker_ids,
                            seed=seed,
                            latency_probes=microbenchmark_config.latency_probes,
                            spikes_per_worker=microbenchmark_config.spikes_per_worker,
                            nats_url=nats_url,
                        )
                    )

    rows.sort(
        key=lambda row: (
            str(row["transport"]),
            int(row["shard_count"]),
            int(row["seed"]),
        )
    )
    return rows


def _run_single_benchmark(
    *,
    transport_name: str,
    worker_ids: tuple[str, ...],
    seed: int,
    latency_probes: int,
    spikes_per_worker: int,
    nats_url: str | None,
) -> dict[str, object]:
    transport = _build_transport(
        transport_name=transport_name,
        worker_ids=worker_ids,
        nats_url=nats_url,
    )
    try:
        latency_samples_ms = _measure_latency_phase(
            transport=transport,
            worker_ids=worker_ids,
            seed=seed,
            latency_probes=latency_probes,
        )
        throughput_metrics = _measure_throughput_phase(
            transport=transport,
            worker_ids=worker_ids,
            seed=seed,
            spikes_per_worker=spikes_per_worker,
        )
    finally:
        close = getattr(transport, "close", None)
        if callable(close):
            close()

    return {
        "transport": transport_name,
        "shard_count": len(worker_ids),
        "seed": seed,
        "latency_probes": latency_probes,
        "spikes_per_worker": spikes_per_worker,
        "total_spikes": throughput_metrics["total_spikes"],
        "mean_latency_ms": _mean(latency_samples_ms),
        "p50_latency_ms": _percentile(latency_samples_ms, 0.50),
        "p95_latency_ms": _percentile(latency_samples_ms, 0.95),
        "elapsed_seconds": throughput_metrics["elapsed_seconds"],
        "spikes_per_second": throughput_metrics["spikes_per_second"],
        "cost_per_spike_seconds": throughput_metrics["cost_per_spike_seconds"],
    }


def _build_transport(
    *,
    transport_name: str,
    worker_ids: tuple[str, ...],
    nats_url: str | None,
) -> InMemoryTransport | NatsTransport:
    if transport_name == "in-memory":
        return InMemoryTransport()
    if nats_url is None:
        raise RuntimeError("A NATS URL is required for the NATS transport benchmark")
    return NatsTransport(
        nats_url=nats_url,
        subscribed_worker_ids=worker_ids,
    )


def _measure_latency_phase(
    *,
    transport: InMemoryTransport | NatsTransport,
    worker_ids: tuple[str, ...],
    seed: int,
    latency_probes: int,
) -> list[float]:
    latency_samples_ms: list[float] = []

    for probe_index in range(latency_probes):
        worker_id = worker_ids[probe_index % len(worker_ids)]
        message = _build_routed_spike(
            iteration_id=f"latency-{seed}-{probe_index}",
            source_id=f"source-{seed}-{probe_index}",
            value=1.0,
        )

        started_at = time.perf_counter()
        transport.publish(worker_id, message)
        _wait_for_message(
            transport=transport,
            worker_id=worker_id,
            expected_message_count=1,
        )
        finished_at = time.perf_counter()
        latency_samples_ms.append((finished_at - started_at) * 1000.0)

    return latency_samples_ms


def _measure_throughput_phase(
    *,
    transport: InMemoryTransport | NatsTransport,
    worker_ids: tuple[str, ...],
    seed: int,
    spikes_per_worker: int,
) -> dict[str, float | int]:
    total_spikes = len(worker_ids) * spikes_per_worker
    if total_spikes == 0:
        return {
            "total_spikes": 0,
            "elapsed_seconds": 0.0,
            "spikes_per_second": 0.0,
            "cost_per_spike_seconds": 0.0,
        }

    started_at = time.perf_counter()
    for source_worker_index, _source_worker_id in enumerate(worker_ids):
        target_worker_id = worker_ids[(source_worker_index + 1) % len(worker_ids)]
        for spike_index in range(spikes_per_worker):
            transport.publish(
                target_worker_id,
                _build_routed_spike(
                    iteration_id=f"throughput-{seed}-{source_worker_index}-{spike_index}",
                    source_id=f"source-{seed}-{source_worker_index}",
                    value=1.0,
                ),
            )

    received_spikes = 0
    deadline = time.perf_counter() + max(5.0, total_spikes * 0.01)
    while received_spikes < total_spikes:
        progress_made = False
        for worker_id in worker_ids:
            queued_messages = transport.poll(worker_id)
            if queued_messages:
                progress_made = True
                received_spikes += len(queued_messages)
        if received_spikes >= total_spikes:
            break
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                f"Timed out draining throughput messages: received {received_spikes} of {total_spikes}"
            )
        if not progress_made:
            time.sleep(0.001)

    elapsed_seconds = time.perf_counter() - started_at
    spikes_per_second = total_spikes / elapsed_seconds if elapsed_seconds > 0 else 0.0
    cost_per_spike_seconds = (
        elapsed_seconds / total_spikes if total_spikes > 0 else 0.0
    )
    return {
        "total_spikes": total_spikes,
        "elapsed_seconds": elapsed_seconds,
        "spikes_per_second": spikes_per_second,
        "cost_per_spike_seconds": cost_per_spike_seconds,
    }


def _wait_for_message(
    *,
    transport: InMemoryTransport | NatsTransport,
    worker_id: str,
    expected_message_count: int,
    timeout_seconds: float = 5.0,
) -> None:
    deadline = time.perf_counter() + timeout_seconds
    received_messages = 0
    while received_messages < expected_message_count:
        queued_messages = transport.poll(worker_id)
        if queued_messages:
            received_messages += len(queued_messages)
            continue
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {expected_message_count} message(s) on {worker_id}"
            )
        time.sleep(0.001)


def _build_routed_spike(
    *,
    iteration_id: str,
    source_id: str,
    value: float,
) -> RoutedSpike:
    return RoutedSpike(
        iteration_id=iteration_id,
        source_id=source_id,
        target_ids=("benchmark-target",),
        value=value,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered_values = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered_values)) - 1)
    return ordered_values[index]


def _build_worker_ids(shard_count: int) -> tuple[str, ...]:
    return tuple(f"worker-{worker_index}" for worker_index in range(shard_count))


def write_results_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "transport",
        "shard_count",
        "seed",
        "latency_probes",
        "spikes_per_worker",
        "total_spikes",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "elapsed_seconds",
        "spikes_per_second",
        "cost_per_spike_seconds",
    ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def _managed_nats_server(
    microbenchmark_config: MicrobenchmarkConfig,
):
    if "nats" not in microbenchmark_config.transports:
        yield None
        return

    env_nats_url = os.environ.get("DOPENET_NATS_URL")
    if env_nats_url:
        yield env_nats_url
        return

    if shutil.which("nats-server") is None:
        raise RuntimeError(
            "nats-server is required for NATS transport microbenchmarks"
        )

    configured_nats_url = _resolve_configured_nats_url(microbenchmark_config.config_path)
    nats_url, nats_process = _start_nats_server(configured_nats_url)
    try:
        yield nats_url
    finally:
        nats_process.terminate()
        nats_process.wait(timeout=5)


def _resolve_configured_nats_url(config_path: Path | None) -> str | None:
    if config_path is None or not config_path.exists():
        return None

    config: dict[str, str] = {}
    for raw_line in config_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        config[key.strip()] = value.strip()
    nats_url = config.get("nats_url")
    return nats_url if nats_url else None


def _start_nats_server(configured_nats_url: str | None) -> tuple[str, subprocess.Popen[str]]:
    if configured_nats_url is None:
        port = _find_free_port()
        host = "127.0.0.1"
        nats_url = f"nats://{host}:{port}"
    else:
        parsed_url = urlparse(configured_nats_url)
        if parsed_url.scheme != "nats":
            raise ValueError("Configured nats_url must use the nats:// scheme")
        if parsed_url.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError(
                "Configured nats_url must point to localhost when auto-starting nats-server"
            )
        port = parsed_url.port or _find_free_port()
        host = "127.0.0.1"
        nats_url = f"nats://{host}:{port}"

    process = subprocess.Popen(
        ["nats-server", "-a", host, "-p", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Unable to start nats-server")
        if _is_port_open(host, port):
            return nats_url, process
        time.sleep(0.05)

    process.terminate()
    process.wait(timeout=5)
    raise RuntimeError("Timed out waiting for nats-server to start")


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _validate_requested_transports(transports: tuple[str, ...]) -> None:
    if "nats" not in transports:
        return
    if importlib.util.find_spec("nats") is None:
        raise RuntimeError("nats-py is required for NATS transport microbenchmarks")


def _parse_args() -> MicrobenchmarkConfig:
    parser = argparse.ArgumentParser(
        description="Run a pure transport microbenchmark for DopaNet transports"
    )
    parser.add_argument("--transports", default="in-memory")
    parser.add_argument("--shard-counts", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument(
        "--latency-probes",
        type=int,
        default=DEFAULT_LATENCY_PROBES,
    )
    parser.add_argument(
        "--spikes-per-worker",
        type=int,
        default=DEFAULT_SPIKES_PER_WORKER,
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    arguments = parser.parse_args()

    try:
        return MicrobenchmarkConfig(
            transports=_parse_transport_list(arguments.transports),
            shard_counts=_parse_int_list(arguments.shard_counts, field_name="shard-counts"),
            seeds=_parse_int_list(arguments.seeds, field_name="seeds"),
            latency_probes=arguments.latency_probes,
            spikes_per_worker=arguments.spikes_per_worker,
            output_csv=arguments.output_csv,
            config_path=arguments.config,
        )
    except ValueError as error:
        parser.error(str(error))


def _parse_transport_list(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("transports must be a comma-separated list")
    return tuple(parts)


def _parse_int_list(value: str, *, field_name: str) -> tuple[int, ...]:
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

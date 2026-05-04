from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dopenet.transport.nats import NatsTransport


def test_worker_process_returns_snapshot_over_nats(tmp_path: Path) -> None:
    if shutil.which("nats-server") is None:
        pytest.skip("nats-server is not installed")

    pytest.importorskip("nats")

    root = Path(__file__).resolve().parents[2]
    nats_url = f"nats://127.0.0.1:{_find_free_port()}"
    config_path = tmp_path / "nats.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"nats_url: {nats_url}",
                "vote_subject: brainstem",
                "poll_interval_ms: 50",
            ]
        )
    )

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(root / "src")
    )

    nats_process = subprocess.Popen(
        ["nats-server", "-a", "127.0.0.1", "-p", nats_url.rsplit(':', maxsplit=1)[1]],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    worker_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dopenet.app.worker_process",
            "--worker-id",
            "worker-a",
            "--config",
            str(config_path),
        ],
        cwd=root,
        env=env,
    )
    transport: NatsTransport | None = None

    try:
        time.sleep(0.5)
        transport = NatsTransport(nats_url=nats_url)
        snapshot = transport.request_snapshot("worker-a", timeout_seconds=5.0)

        assert snapshot["worker_id"] == "worker-a"
        assert snapshot["neurons"]
        first_neuron = snapshot["neurons"][0]
        assert first_neuron["neuron_id"]
        assert "threshold" in first_neuron
        assert "learning_rate" in first_neuron
        assert "membrane" in first_neuron
        assert isinstance(first_neuron["incoming_weights"], dict)
    finally:
        if transport is not None:
            transport.close()
        worker_process.terminate()
        worker_process.wait(timeout=5)
        nats_process.terminate()
        nats_process.wait(timeout=5)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.experiments import train_binary
from dopenet.transport.nats import NatsTransport


def test_workers_report_iteration_completion_over_nats(tmp_path: Path) -> None:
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
        ["nats-server", "-a", "127.0.0.1", "-p", nats_url.rsplit(":", maxsplit=1)[1]],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    expected_worker_ids = train_binary._nats_worker_ids()
    worker_processes: list[subprocess.Popen[str]] = []
    transport: NatsTransport | None = None

    try:
        transport = NatsTransport(
            nats_url=nats_url,
            vote_subject="brainstem",
        )
        worker_processes = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dopenet.app.worker_process",
                    "--worker-id",
                    worker_id,
                    "--config",
                    str(config_path),
                ],
                cwd=root,
                env=env,
            )
            for worker_id in expected_worker_ids
        ]
        ready_worker_ids = transport.wait_for_ready_workers(
            expected_worker_ids=expected_worker_ids,
            timeout_seconds=5.0,
        )
        brainstem, _ = train_binary._build_nats_brainstem(
            transport,
            experiment_config=train_binary.ExperimentConfig(),
            class_ids=(0, 1),
        )
        sample = BinaryFashionMnistSample(
            sample_id="nats-barrier-sample",
            label=0,
            activations=(InputActivation(index=0, value=1.0),),
        )

        brainstem.inject_stimulus(
            train_binary.load_binary_stimulus(
                iteration_id="iter-0",
                sample=sample,
            )
        )
        completions, spike_count, reward_count = train_binary._wait_for_nats_iteration_completion(
            brainstem=brainstem,
            transport=transport,
            iteration_id="iter-0",
        )

        assert set(ready_worker_ids) == set(expected_worker_ids)
        assert {completion.worker_id for completion in completions} == set(expected_worker_ids)
        assert {completion.iteration_id for completion in completions} == {"iter-0"}
        assert spike_count > 0
        assert reward_count == 0
    finally:
        if transport is not None:
            transport.close()
        for worker_process in worker_processes:
            worker_process.terminate()
            worker_process.wait(timeout=5)
        nats_process.terminate()
        nats_process.wait(timeout=5)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

import os
import tempfile
from pathlib import Path


def parse_class_ids_argument(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("class ids must be a comma-separated list of integers")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError("class ids must be a comma-separated list of integers") from error


def load_runtime_config(path: Path) -> dict[str, str]:
    config: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        config[key.strip()] = value.strip()
    return config


def write_runtime_config(
    *,
    nats_url: str,
    vote_subject: str,
    poll_interval_ms: str,
) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="dopenet-nats-"))
    config_path = temp_dir / "nats.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"nats_url: {nats_url}",
                f"vote_subject: {vote_subject}",
                f"poll_interval_ms: {poll_interval_ms}",
            ]
        )
    )
    return config_path


def resolve_data_dir(data_dir: Path | None) -> Path:
    if data_dir is not None:
        return data_dir

    env_dir = os.environ.get("DOPENET_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".dopenet-data" / "fashion-mnist-official"

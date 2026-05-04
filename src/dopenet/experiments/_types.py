from dataclasses import dataclass
from pathlib import Path

DEFAULT_HIDDEN_THRESHOLD = 1.0
DEFAULT_VOTE_THRESHOLD = 0.5
DEFAULT_VOTE_HIGH_WEIGHT = 0.75
DEFAULT_VOTE_LOW_WEIGHT = 0.15
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MIN_WEIGHT = 0.0
DEFAULT_MAX_WEIGHT = 3.0
DEFAULT_PATCH_SIZE = 4
DEFAULT_STRIDE = 4
DEFAULT_SHARD_COUNT = 2
DEFAULT_MAX_ITERATIONS = 10
DEFAULT_EPOCHS = 1
DEFAULT_ACTIVATION_THRESHOLD = 0.2
DEFAULT_DATASET_CLASS_IDS = (7, 9)
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_SPLIT_SEED = 0
DEFAULT_MAX_TRAIN_SAMPLES = 200
DEFAULT_MAX_EVAL_SAMPLES = 100

TRANSPORT_CHOICES = ("in-memory", "nats")
MODEL_SELECTION_CHOICES = ("final", "best")
CONFIDENCE_REWARD_MODE_CHOICES = ("none", "margin", "margin_support")
REWARD_ABLATION_MODE_CHOICES = ("none", "random_sign")
TRACE_ABLATION_MODE_CHOICES = ("none", "no_post_gate")

WORKER_ENV_KEYS = {
    "patch_size": "DOPENET_EXPERIMENT_PATCH_SIZE",
    "stride": "DOPENET_EXPERIMENT_STRIDE",
    "shard_count": "DOPENET_EXPERIMENT_SHARD_COUNT",
    "hidden_threshold": "DOPENET_EXPERIMENT_HIDDEN_THRESHOLD",
    "vote_threshold": "DOPENET_EXPERIMENT_VOTE_THRESHOLD",
    "learning_rate": "DOPENET_EXPERIMENT_LEARNING_RATE",
    "min_weight": "DOPENET_EXPERIMENT_MIN_WEIGHT",
    "max_weight": "DOPENET_EXPERIMENT_MAX_WEIGHT",
    "class_ids": "DOPENET_EXPERIMENT_CLASS_IDS",
    "trace_ablation_mode": "DOPENET_EXPERIMENT_TRACE_ABLATION_MODE",
}


@dataclass(slots=True)
class ExperimentConfig:
    transport: str = "in-memory"
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    epochs: int = DEFAULT_EPOCHS
    output_json: Path | None = None
    data_dir: Path | None = None
    config_path: Path | None = None
    patch_size: int = DEFAULT_PATCH_SIZE
    stride: int = DEFAULT_STRIDE
    shard_count: int = DEFAULT_SHARD_COUNT
    hidden_threshold: float = DEFAULT_HIDDEN_THRESHOLD
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD
    learning_rate: float = DEFAULT_LEARNING_RATE
    min_weight: float = DEFAULT_MIN_WEIGHT
    max_weight: float = DEFAULT_MAX_WEIGHT
    confidence_reward_mode: str = "none"
    confidence_strength: float = 0.0
    confidence_support_bias: float = 2.0
    model_selection: str = "best"
    patience: int | None = None
    train_ratio: float = DEFAULT_TRAIN_RATIO
    seed: int = DEFAULT_SPLIT_SEED
    max_train_samples: int | None = DEFAULT_MAX_TRAIN_SAMPLES
    max_eval_samples: int | None = DEFAULT_MAX_EVAL_SAMPLES
    class_ids: tuple[int, ...] | None = None
    activation_threshold: float = DEFAULT_ACTIVATION_THRESHOLD
    vote_high_weight: float = DEFAULT_VOTE_HIGH_WEIGHT
    vote_low_weight: float = DEFAULT_VOTE_LOW_WEIGHT
    reward_ablation_mode: str = "none"
    trace_ablation_mode: str = "none"

    def __post_init__(self) -> None:
        if self.transport not in TRANSPORT_CHOICES:
            raise ValueError(f"transport must be one of {TRANSPORT_CHOICES}")
        if self.model_selection not in MODEL_SELECTION_CHOICES:
            raise ValueError(
                f"model_selection must be one of {MODEL_SELECTION_CHOICES}"
            )
        if self.confidence_reward_mode not in CONFIDENCE_REWARD_MODE_CHOICES:
            raise ValueError(
                "confidence_reward_mode must be one of "
                f"{CONFIDENCE_REWARD_MODE_CHOICES}"
            )
        if self.reward_ablation_mode not in REWARD_ABLATION_MODE_CHOICES:
            raise ValueError(
                f"reward_ablation_mode must be one of {REWARD_ABLATION_MODE_CHOICES}"
            )
        if self.trace_ablation_mode not in TRACE_ABLATION_MODE_CHOICES:
            raise ValueError(
                f"trace_ablation_mode must be one of {TRACE_ABLATION_MODE_CHOICES}"
            )
        if self.epochs <= 0:
            raise ValueError("epochs must be greater than 0")
        if self.patch_size <= 0:
            raise ValueError("patch size must be greater than 0")
        if self.stride <= 0:
            raise ValueError("stride must be greater than 0")
        if self.shard_count <= 0:
            raise ValueError("shard count must be greater than 0")
        if self.min_weight < 0:
            raise ValueError("min weight must be greater than or equal to 0")
        if self.max_weight < self.min_weight:
            raise ValueError("max weight must be greater than or equal to min weight")
        if not 0.0 <= self.confidence_strength <= 1.0:
            raise ValueError("confidence strength must be between 0.0 and 1.0")
        if self.confidence_support_bias <= 0.0:
            raise ValueError("confidence support bias must be greater than 0.0")
        if self.patience is not None and self.patience <= 0:
            raise ValueError("patience must be greater than 0")
        if not 0.0 < self.train_ratio < 1.0:
            raise ValueError("train ratio must be between 0 and 1")
        if self.max_train_samples is not None and self.max_train_samples <= 0:
            raise ValueError("max train samples must be greater than 0")
        if self.max_eval_samples is not None and self.max_eval_samples <= 0:
            raise ValueError("max eval samples must be greater than 0")
        if self.class_ids is not None:
            unique_class_ids = tuple(dict.fromkeys(self.class_ids))
            if len(unique_class_ids) < 2:
                raise ValueError("class ids must contain at least two unique values")
            self.class_ids = unique_class_ids


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    train_samples: int
    eval_samples: int
    train_class_counts: dict[int, int]
    eval_class_counts: dict[int, int]


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    experiment_config: ExperimentConfig
    dataset_summary: DatasetSummary
    metrics: dict[str, object]
    evaluation_metrics: dict[str, object]
    vote_weight_min: float
    vote_weight_max: float

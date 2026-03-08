"""Central configuration for the prompt-optimizer project."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root – resolved relative to this file so it works both locally
# and on Colab after cloning the repo.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    name: str = "mistralai/Mistral-7B-Instruct-v0.2"
    trust_remote_code: bool = True
    torch_dtype: str = "float16"  # "float16" | "bfloat16" | "auto"


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class LoraConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 1024
    logging_steps: int = 10
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    report_to: str = "none"
    seed: int = 42


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    do_sample: bool = True


@dataclass
class DatasetConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    train_file: str = "train.jsonl"
    val_file: str = "val.jsonl"
    val_split: float = 0.1
    seed: int = 42
    max_samples: Optional[int] = None  # limit for quick tests


@dataclass
class EvalConfig:
    max_token_threshold: int = 300
    min_compression_ratio: float = 0.5


@dataclass
class UIConfig:
    server_name: str = "0.0.0.0"
    server_port: int = 7860
    share: bool = False


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    # ---- adapter / output helpers ------------------------------------------
    @property
    def adapter_dir(self) -> Path:
        return PROJECT_ROOT / "outputs" / "adapter"

    @property
    def merged_dir(self) -> Path:
        return PROJECT_ROOT / "outputs" / "merged"


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def _merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*."""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


# Registry of known nested dataclass types for reliable resolution
_DATACLASS_REGISTRY: dict[str, type] = {
    "model": ModelConfig,
    "quantization": QuantizationConfig,
    "lora": LoraConfig,
    "training": TrainingConfig,
    "generation": GenerationConfig,
    "dataset": DatasetConfig,
    "evaluation": EvalConfig,
    "ui": UIConfig,
}


def _dict_to_dataclass(dc_cls: type, data: dict) -> Any:
    """Instantiate a nested dataclass hierarchy from a plain dict."""
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, dict) and key in _DATACLASS_REGISTRY:
            kwargs[key] = _dict_to_dataclass(_DATACLASS_REGISTRY[key], value)
        else:
            kwargs[key] = value
    return dc_cls(**kwargs)


def load_config(yaml_path: Optional[str | Path] = None) -> Config:
    """Load configuration from a YAML file, falling back to defaults."""
    if yaml_path is None:
        yaml_path = PROJECT_ROOT / "configs" / "default.yaml"
    path = Path(yaml_path)
    if path.exists():
        logger.info("Loading config from %s", path)
        with open(path, "r", encoding="utf-8") as fh:
            overrides = yaml.safe_load(fh) or {}
        # Build default dict, merge overrides, convert back
        import dataclasses

        base = dataclasses.asdict(Config())
        merged = _merge(base, overrides)
        return _dict_to_dataclass(Config, merged)
    logger.info("No config file found at %s – using defaults.", path)
    return Config()

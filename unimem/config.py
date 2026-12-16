from dataclasses import asdict, dataclass, field, is_dataclass
from typing import get_type_hints

import yaml


@dataclass
class ModelConfig:
    base: str = "models/backbone"
    latent_len: int = 16
    softprompt_len: int = 8
    encoder_rank: int = 16
    encoder_alpha: float = 32.0
    encoder_dropout: float = 0.05
    encoder_targets: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    modulator_targets: list = field(default_factory=lambda: ["q_proj", "v_proj", "o_proj"])
    modulator_rank: int = 32
    modulator_scale: float = 1.0
    cond_dim: int = 128
    depth_dim: int = 32
    type_dim: int = 32
    head_dim: int = 512
    modulator_dropout: float = 0.1
    gradient_checkpointing: bool = True


@dataclass
class DataConfig:
    task: str = "personamem"
    root: str = "data/personamem"
    max_docs: int = 50


@dataclass
class SFTConfig:
    share: float = 0.5
    samples: int = 32
    keep: int = 4
    min_reward: float = 1.0
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 1
    lr: float = 1e-4
    lr_proj: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0


@dataclass
class GRPOConfig:
    epochs: int = 4
    group_size: int = 16
    queries_per_step: int = 2
    updates_per_batch: int = 1
    temperature: float = 1.0
    top_p: float = 0.95
    clip_ratio: float = 0.2
    kl_coef: float = 0.04
    lr: float = 3e-5
    lr_proj: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    reward: list = field(default_factory=lambda: ["accuracy"])
    normalize_advantages: bool = False
    min_spread: float = 0.0
    eval_every: int = 0


@dataclass
class EvalConfig:
    batch_size: int = 16
    max_new_tokens: int = 256


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 42
    output_dir: str = "runs"


def _merge(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _build(cls, values):
    hints = get_type_hints(cls)
    kwargs = {}
    for key, value in values.items():
        kind = hints[key]
        if is_dataclass(kind):
            value = _build(kind, value)
        elif kind in (int, float) and not isinstance(value, bool):
            value = kind(value)
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path=None, overrides=()):
    values = asdict(Config())
    if path:
        with open(path) as f:
            _merge(values, yaml.safe_load(f) or {})
    for item in overrides:
        key, raw = item.split("=", 1)
        node = values
        *parents, leaf = key.split(".")
        for name in parents:
            node = node[name]
        node[leaf] = yaml.safe_load(raw)
    return _build(Config, values)


def save_config(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)

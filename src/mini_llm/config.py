from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T")


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_dim: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    sliding_window: int = 512
    sliding_window_pattern: str = "SSSF"
    attn_logit_softcap: float = 50.0
    final_logit_softcap: float = 30.0
    bigram_vocab_size: int = 32768
    mtp_steps: int = 2
    mtp_loss_weight: float = 0.2
    mup_base_dim: int = 256
    use_value_embeds: bool = True
    use_x0_skip: bool = True
    use_smear_gate: bool = True
    use_attn_gate: bool = True
    use_xsa: bool = True
    use_loom: bool = True
    loom_d_k: int = 24
    loom_d_r: int = 128
    loom_rope_dim: int = 16
    loom_ffn_m_dim: int = 768
    # Mixture of Experts
    use_moe: bool = False
    num_experts: int = 8
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    moe_ffn_dim: int = 768
    moe_aux_loss_coef: float = 0.01
    moe_z_loss_coef: float = 1e-3
    moe_use_aux_free_balancing: bool = True
    moe_bias_update_rate: float = 1e-3
    moe_layer_freq: int = 1


@dataclass
class ParallelConfig:
    dp_size: int = 1
    tp_size: int = 1
    ep_size: int = 1
    cp_size: int = 1
    pp_size: int = 1
    use_fsdp2: bool = False
    sequence_parallel: bool = False
    pp_microbatches: int = 4


@dataclass
class DataConfig:
    dataset_name: str = ""
    dataset_config: str | list[str] | None = None
    split: str | list[str] = "train"
    text_field: str = "text"
    streaming: bool = True
    shuffle_buffer_size: int = 10000
    cache_dir: str = "data/cache"
    max_docs: int | None = 50000
    max_tokens_per_batch: int = 8192
    max_seq_len: int = 1024
    num_prefetch: int = 4


@dataclass
class OptimConfig:
    muon_lr: float = 0.023
    adamw_lr: float = 0.008
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-10
    muon_momentum: float = 0.95
    muon_beta2: float = 0.9
    muon_ns_steps: int = 5
    muon_momentum_warmup_steps: int = 300
    cautious_wd: bool = True
    grad_clip: float = 1.0
    wsd_warmup_ratio: float = 0.05
    wsd_decay_ratio: float = 0.35
    min_lr_ratio: float = 0.1
    decay_style: Literal["cosine", "1-sqrt"] = "1-sqrt"


@dataclass
class LogConfig:
    backend: Literal["console", "wandb"] = "console"
    project: str = "mini-llm"
    run_name: str | None = None
    log_interval: int = 10


@dataclass
class CheckpointConfig:
    dir: str = "checkpoints/pretrain"
    save_interval: int = 500
    keep_last_n: int = 3
    resume_from: str | None = None


@dataclass
class TokenizerConfig:
    dataset_name: str = ""
    dataset_config: str | list[str] | None = None
    split: str | list[str] = "train"
    text_field: str = "text"
    max_docs: int = 50000
    vocab_size: int = 32768
    save_path: str = "checkpoints/tokenizer.json"


@dataclass
class PretrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    max_steps: int = 1000
    grad_accum_steps: int = 4
    use_fp8: bool = False
    use_fsdp2: bool = False
    compile_model: bool = False
    use_cuda_graphs: bool = False
    max_docs_per_batch: int = 64
    seed: int = 42
    tokenizer_path: str = "checkpoints/tokenizer.json"


@dataclass
class SFTConfig:
    init_from: str = "checkpoints/pretrain/latest"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(dir="checkpoints/sft"))
    max_steps: int = 500
    grad_accum_steps: int = 4
    use_fp8: bool = False
    use_fsdp2: bool = False
    seed: int = 42
    enable_thinking: bool = True


@dataclass
class DPOConfig:
    init_from: str = "checkpoints/sft/latest"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(dir="checkpoints/dpo"))
    max_steps: int = 300
    grad_accum_steps: int = 4
    beta: float = 0.1
    label_smoothing: float = 0.0
    max_length: int = 1024
    max_prompt_length: int = 512
    batch_size: int = 4
    seed: int = 42


@dataclass
class EnvConfig:
    backend: Literal["none", "openenv", "harbor", "nemo_gym", "verifiers", "auto"] = "none"
    env_id: str | None = None
    base_url: str | None = None
    tools: list[str] = field(default_factory=list)
    max_turns: int = 4
    timeout_s: float = 5.0
    use_docker: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GRPOConfig:
    init_from: str = "checkpoints/dpo/latest"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(dir="checkpoints/grpo"))
    max_steps: int = 200
    num_generations: int = 4
    num_iterations: int = 2
    mini_batch_size: int = 0
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    importance_sampling: Literal["gspo", "token"] = "gspo"
    kl_beta: float = 0.0
    batch_size: int = 4
    reward_type: str = "auto"
    enable_thinking: bool = True
    seed: int = 42


@dataclass
class TeacherDomainConfig:
    domain: str = "general"
    model: str = "checkpoints/teacher/latest"
    dataset_name: str = ""
    dataset_config: str | list[str] | None = None
    split: str | list[str] = "train"
    max_docs: int | None = 5000
    weight: float = 1.0
    env: EnvConfig = field(default_factory=EnvConfig)


@dataclass
class OPDConfig:
    init_from: str = "checkpoints/dpo/latest"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    teachers: list[TeacherDomainConfig] = field(default_factory=list)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(dir="checkpoints/opd"))
    max_steps: int = 200
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    kl_coef: float = 1.0
    batch_size: int = 4
    enable_thinking: bool = True
    offload_teachers_to_cpu: bool = False
    seed: int = 42


@dataclass
class ServeConfig:
    checkpoint_path: str = "checkpoints/sft/latest"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    model_name: str = "mini-llm"
    host: str = "0.0.0.0"
    port: int = 8000
    precision: Literal["bf16", "fp8", "fp4"] = "bf16"
    fp4_group_size: int = 128
    kv_cache_blocks: int = 512
    kv_block_size: int = 16
    use_speculative: bool = True


def to_dict(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def from_dict(cls: type[T], data: dict[str, Any] | None) -> T:
    if data is None:
        return cls()
    hints = get_type_hints(cls)
    valid = {f.name for f in fields(cls)}
    # Fail fast on unknown keys so YAML or CLI override typos are never silently ignored.
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown config fields for {cls.__name__}: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        ftype = hints.get(f.name, f.type)
        origin, args = get_origin(ftype), get_args(ftype)
        if is_dataclass(ftype) and isinstance(val, dict):
            kwargs[f.name] = from_dict(ftype, val)
        elif origin is list and isinstance(val, list) and args and is_dataclass(args[0]):
            kwargs[f.name] = [from_dict(args[0], x) if isinstance(x, dict) else x for x in val]
        elif origin is tuple and isinstance(val, list):
            kwargs[f.name] = tuple(t(v) for t, v in zip(args, val)) if len(args) == len(val) else tuple(val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be 'key=value', got: {item!r}")
        key, raw_val = item.split("=", 1)
        cur = data
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(cur.get(part), dict):
                cur[part] = {}
            cur = cur[part]
        # Parse via yaml.safe_load so dotted CLI overrides preserve ints, bools, lists, and nulls.
        cur[parts[-1]] = yaml.safe_load(raw_val)
    return data


def load_config(cls: type[T], path: str | Path, overrides: list[str] | None = None) -> T:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        apply_overrides(data, overrides)
    return from_dict(cls, data)

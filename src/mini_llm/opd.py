from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from mini_llm.config import DataConfig, EnvConfig, OPDConfig, TeacherDomainConfig, from_dict, to_dict
from mini_llm.data import load_rlvr_dataset
from mini_llm.dpo import pack_masked_completion_sequences, packed_token_logprobs
from mini_llm.envs import RLEnvironment, build_env
from mini_llm.grpo import build_chat_prompt_ids, collect_rollouts
from mini_llm.model import Transformer
from mini_llm.optim import WSDScheduler, build_optimizer
from mini_llm.sft import load_base_model
from mini_llm.tokenizer import BPETokenizer, TiktokenTokenizer, load_tokenizer
from mini_llm.train_utils import (
    Logger,
    cleanup_distributed,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    setup_distributed,
)


@dataclass
class _DomainTeacher:
    domain: str
    weight: float
    model: Transformer
    examples: list[dict[str, Any]]
    env: RLEnvironment | None = None
    max_turns: int = 4


def _normalize_examples(items: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in items:
        if isinstance(row, str) and row.strip():
            out.append({"prompt": row.strip()})
        elif isinstance(row, dict):
            prompt = row.get("prompt") or row.get("problem") or row.get("question") or row.get("text")
            if prompt and str(prompt).strip():
                out.append({**row, "prompt": str(prompt).strip()})
    return out


def _load_teacher_model(model_or_path: Transformer | str | Path, device: torch.device, dtype: torch.dtype) -> Transformer:
    t_model = model_or_path if isinstance(model_or_path, Transformer) else load_base_model(model_or_path, device)[0]
    t_model = t_model.to(device=device, dtype=dtype).eval()
    t_model.requires_grad_(False)
    return t_model


def _resolve_spec_env(spec: dict[str, Any], owned_envs: list[RLEnvironment]) -> tuple[RLEnvironment | None, int]:
    max_turns = int(spec.get("max_turns", 4))
    raw_env = spec.get("env")
    if isinstance(raw_env, RLEnvironment):
        return raw_env, max_turns
    if isinstance(raw_env, (EnvConfig, dict)):
        ecfg = raw_env if isinstance(raw_env, EnvConfig) else from_dict(EnvConfig, raw_env)
        env = build_env(ecfg)
        if env is not None:
            owned_envs.append(env)
        return env, int(spec.get("max_turns", ecfg.max_turns))
    return None, max_turns


def _build_domain_teachers(
    cfg: OPDConfig,
    domain_teachers: Sequence[dict[str, Any]] | None,
    store_device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[_DomainTeacher], list[RLEnvironment]]:
    teachers: list[_DomainTeacher] = []
    owned_envs: list[RLEnvironment] = []

    if domain_teachers is not None:
        for idx, spec in enumerate(domain_teachers):
            domain = str(spec.get("domain", f"domain_{idx}"))
            env, max_turns = _resolve_spec_env(spec, owned_envs)
            raw_items = spec.get("examples") or spec.get("tasks") or spec.get("prompts")
            if raw_items is not None:
                examples = _normalize_examples(raw_items)
            elif env is not None:
                examples = _normalize_examples(env.load_tasks())
            else:
                examples = []
            if not examples:
                raise ValueError(f"OPD domain {domain!r} has no tasks or prompts.")
            teachers.append(
                _DomainTeacher(
                    domain=domain,
                    weight=float(spec.get("weight", 1.0)),
                    model=_load_teacher_model(spec["model"], store_device, dtype),
                    examples=examples,
                    env=env,
                    max_turns=max_turns,
                )
            )
        return teachers, owned_envs

    if not cfg.teachers:
        raise ValueError("OPD requires at least one domain teacher in `cfg.teachers` or `domain_teachers`.")

    for tcfg in cfg.teachers:
        assert isinstance(tcfg, TeacherDomainConfig)
        env = build_env(tcfg.env)
        if env is not None:
            owned_envs.append(env)
        if not tcfg.dataset_name and env is not None:
            examples = env.load_tasks(max_tasks=tcfg.max_docs) or [
                {"prompt": "Solve the environment task.", "task_type": tcfg.env.backend}
            ]
        else:
            buf = cfg.data.shuffle_buffer_size
            if tcfg.max_docs is not None and buf > 0:
                buf = min(buf, max(64, int(tcfg.max_docs) * 4))
            dcfg = SimpleNamespace(
                data=DataConfig(
                    dataset_name=tcfg.dataset_name,
                    dataset_config=tcfg.dataset_config,
                    split=tcfg.split,
                    streaming=cfg.data.streaming,
                    shuffle_buffer_size=buf,
                    max_docs=tcfg.max_docs,
                ),
                seed=cfg.seed,
            )
            examples = load_rlvr_dataset(dcfg, env=env)
        if not examples:
            raise ValueError(f"OPD domain {tcfg.domain!r} has no tasks or prompts.")
        teachers.append(
            _DomainTeacher(
                domain=tcfg.domain,
                weight=float(tcfg.weight),
                model=_load_teacher_model(tcfg.model, store_device, dtype),
                examples=examples,
                env=env,
                max_turns=int(tcfg.env.max_turns),
            )
        )
    return teachers, owned_envs


def train_opd(
    cfg: OPDConfig,
    tokenizer: BPETokenizer | TiktokenTokenizer | None = None,
    domain_teachers: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Multi-Teacher On-Policy Distillation via token-level reverse KL on student rollouts."""
    dist_info = setup_distributed()
    set_seed(cfg.seed + dist_info.rank)
    logger = Logger.from_config(cfg.log, config=cfg, rank=dist_info.rank)
    owned_envs: list[RLEnvironment] = []

    try:
        if tokenizer is None:
            tokenizer = load_tokenizer(cfg.tokenizer_path)

        device = dist_info.device
        use_cuda = device.type == "cuda"
        model, model_cfg = load_base_model(cfg.init_from, device)
        teacher_dtype = torch.bfloat16 if use_cuda else torch.float32
        offload = bool(cfg.offload_teachers_to_cpu and device.type != "cpu")
        store_device = torch.device("cpu") if offload else device

        teachers, owned_envs = _build_domain_teachers(cfg, domain_teachers, store_device, teacher_dtype)
        optimizer = build_optimizer(model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)

        start_step = 0
        if cfg.checkpoint.resume_from:
            ckpt = load_checkpoint(cfg.checkpoint.resume_from, model, optimizer, scheduler)
            start_step = int(ckpt["step"])

        rng = random.Random(cfg.seed + dist_info.rank)
        weights = [max(1e-6, t.weight) for t in teachers]
        save_cfg = {**to_dict(cfg), "model": to_dict(model_cfg)}
        last_metrics: dict[str, float] = {}

        for step in range(start_step + 1, cfg.max_steps + 1):
            chosen = rng.choices(range(len(teachers)), weights=weights, k=cfg.batch_size)
            batch_items: list[tuple[int, dict[str, Any], list[int]]] = []
            by_teacher: dict[int, list[int]] = {}
            for pos, tidx in enumerate(chosen):
                t_obj = teachers[tidx]
                ex = rng.choice(t_obj.examples)
                pids = build_chat_prompt_ids(tokenizer, ex, env=t_obj.env, enable_thinking=cfg.enable_thinking)
                batch_items.append((tidx, ex, pids))
                by_teacher.setdefault(tidx, []).append(pos)

            full_seqs: list[tuple[list[int], list[int]]] = [([], []) for _ in batch_items]
            total_env_steps = 0
            for tidx, positions in by_teacher.items():
                t_obj = teachers[tidx]
                seqs, _, _, env_steps = collect_rollouts(
                    model,
                    tokenizer,
                    [batch_items[p][2] for p in positions],
                    cfg.max_new_tokens,
                    cfg.temperature,
                    cfg.top_p,
                    device,
                    env=t_obj.env,
                    examples=[batch_items[p][1] for p in positions],
                    max_turns=t_obj.max_turns,
                )
                total_env_steps += env_steps
                for pos, seq in zip(positions, seqs):
                    full_seqs[pos] = seq

            packed = pack_masked_completion_sequences(full_seqs, tokenizer.bos_id, device)
            valid = packed["labels"] != -100
            teacher_logps = torch.zeros(int(packed["input_ids"].shape[0]), device=device, dtype=torch.float32)
            cu = packed["cu_seqlens"].tolist()

            # Score each domain's on-policy student rollouts with its matching specialist teacher.
            for tidx, positions in by_teacher.items():
                t_model = teachers[tidx].model.to(device) if offload else teachers[tidx].model
                try:
                    sub = pack_masked_completion_sequences([full_seqs[p] for p in positions], tokenizer.bos_id, device)
                    with torch.no_grad():
                        sub_lps = packed_token_logprobs(t_model, sub, tokenizer.bos_id, use_cuda)
                    sub_cu = sub["cu_seqlens"].tolist()
                    for local_i, pos in enumerate(positions):
                        teacher_logps[cu[pos] : cu[pos + 1]] = sub_lps[sub_cu[local_i] : sub_cu[local_i + 1]]
                finally:
                    if offload:
                        t_model.to("cpu")

            # Reverse-KL on-policy distillation: adv_t = sg[log pi_teacher - log pi_student] on assistant tokens only.
            model.train()
            optimizer.zero_grad(set_to_none=True)
            student_logps = packed_token_logprobs(model, packed, tokenizer.bos_id, use_cuda)

            domain_kls: dict[str, float] = {}
            if valid.any():
                s_lp, t_lp = student_logps[valid], teacher_logps[valid]
                adv_t = t_lp - s_lp.detach()
                loss = -cfg.kl_coef * (s_lp * adv_t).mean()
                mean_rev_kl = float((-adv_t).mean().item())
                if len(teachers) > 1:
                    seq_ids = packed["seq_ids"]
                    for tidx, positions in by_teacher.items():
                        dom_mask = valid & torch.isin(seq_ids, torch.tensor(positions, device=device, dtype=seq_ids.dtype))
                        if dom_mask.any():
                            domain_kls[f"rev_kl_{teachers[tidx].domain}"] = float(
                                (student_logps[dom_mask].detach() - teacher_logps[dom_mask]).mean().item()
                            )
            else:
                loss, mean_rev_kl = student_logps.sum() * 0.0, 0.0

            loss.backward()
            grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip).item())
                if cfg.optim.grad_clip > 0
                else 0.0
            )
            optimizer.step()
            scheduler.step(step)

            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                last_metrics = {
                    "loss": float(loss.detach().item()),
                    "rev_kl": mean_rev_kl,
                    "rollout_len": sum(sum(m) for _, m in full_seqs) / max(1, len(full_seqs)),
                    "grad_norm": grad_norm,
                    "lr": scheduler.get_last_lr()[0],
                    **domain_kls,
                }
                if total_env_steps > 0:
                    last_metrics["env_steps"] = float(total_env_steps)
                logger.log(last_metrics, step=step)

            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(
                    cfg.checkpoint.dir, model, optimizer, scheduler, step, save_cfg, keep_last_n=cfg.checkpoint.keep_last_n
                )

        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        for env in owned_envs:
            try:
                env.close()
            except Exception:
                pass
        logger.finish()
        cleanup_distributed()

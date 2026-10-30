from __future__ import annotations

from contextlib import nullcontext
import copy
import random
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from mini_llm.config import DPOConfig, to_dict
from mini_llm.data import load_dpo_dataset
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


def pack_masked_completion_sequences(
    sequences: Sequence[tuple[Sequence[int], Sequence[int]]],
    bos_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    """Pack variable-length trajectories, supervising only tokens with mask == 1."""
    total = sum(len(ids) for ids, _ in sequences)
    input_ids = torch.empty(total, dtype=torch.int64)
    labels = torch.full((total,), -100, dtype=torch.int64)
    position_ids = torch.empty(total, dtype=torch.int64)
    prev_token_ids = torch.empty(total, dtype=torch.int64)
    seq_ids = torch.empty(total, dtype=torch.int64)
    cu_seqlens = torch.zeros(len(sequences) + 1, dtype=torch.int32)

    offset = 0
    max_seqlen = 0
    for idx, (ids, mask) in enumerate(sequences):
        n = len(ids)
        t = torch.as_tensor(ids, dtype=torch.int64)
        m = torch.as_tensor(mask, dtype=torch.int64)
        input_ids[offset : offset + n] = t
        position_ids[offset : offset + n] = torch.arange(n, dtype=torch.int64)
        prev_token_ids[offset] = bos_id
        seq_ids[offset : offset + n] = idx
        if n > 1:
            prev_token_ids[offset + 1 : offset + n] = t[:-1]
            # Position t predicts token t+1; supervise only where next-token mask m[t+1] == 1.
            labels[offset : offset + n - 1] = torch.where(m[1:] != 0, t[1:], -100)
        offset += n
        cu_seqlens[idx + 1] = offset
        max_seqlen = max(max_seqlen, n)

    return {
        "input_ids": input_ids.to(device),
        "labels": labels.to(device),
        "position_ids": position_ids.to(device),
        "prev_token_ids": prev_token_ids.to(device),
        "seq_ids": seq_ids.to(device),
        "cu_seqlens": cu_seqlens.to(device),
        "max_seqlen": max_seqlen,
        "num_seqs": len(sequences),
    }


def pack_completion_sequences(
    sequences: Sequence[tuple[Sequence[int], int]],
    bos_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    """Pack `(ids, prompt_len)` pairs, masking prompt tokens to -100."""
    masked = [
        (ids, [0] * min(len(ids), max(0, plen)) + [1] * max(0, len(ids) - max(0, plen)))
        for ids, plen in sequences
    ]
    return pack_masked_completion_sequences(masked, bos_id, device)


def packed_token_logprobs(
    model: Transformer,
    packed: dict[str, torch.Tensor | int],
    bos_id: int,
    use_cuda: bool = False,
) -> torch.Tensor:
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
    with ctx:
        logits = model(
            input_ids=packed["input_ids"],
            position_ids=packed["position_ids"],
            cu_seqlens=packed["cu_seqlens"],
            max_seqlen=int(packed["max_seqlen"]),
            prev_token_ids=packed["prev_token_ids"],
            bos_id=bos_id,
        )
    return -F.cross_entropy(logits.float(), packed["labels"], ignore_index=-100, reduction="none")


def packed_sequence_logprobs(
    model: Transformer,
    packed: dict[str, torch.Tensor | int],
    bos_id: int,
    use_cuda: bool = False,
) -> torch.Tensor:
    # Sum per-token completion log-probs per packed sequence (masked prompt tokens contribute 0).
    token_logps = packed_token_logprobs(model, packed, bos_id, use_cuda)
    seq_logps = torch.zeros(int(packed["num_seqs"]), device=token_logps.device, dtype=torch.float32)
    return seq_logps.scatter_add_(0, packed["seq_ids"], token_logps)


def compute_dpo_loss(
    pi_chosen: torch.Tensor,
    pi_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    chosen_r = beta * (pi_chosen - ref_chosen)
    rejected_r = beta * (pi_rejected - ref_rejected)
    margin = chosen_r - rejected_r
    loss = -((1.0 - label_smoothing) * F.logsigmoid(margin) + label_smoothing * F.logsigmoid(-margin)).mean()
    return loss, {
        "reward_acc": float((margin > 0).float().mean().item()),
        "chosen_reward": float(chosen_r.detach().mean().item()),
        "rejected_reward": float(rejected_r.detach().mean().item()),
    }


def train_dpo(
    cfg: DPOConfig,
    dataset: list[dict] | None = None,
    tokenizer: BPETokenizer | TiktokenTokenizer | None = None,
) -> dict[str, Any]:
    dist_info = setup_distributed()
    set_seed(cfg.seed + dist_info.rank)
    logger = Logger.from_config(cfg.log, config=cfg, rank=dist_info.rank)

    try:
        if tokenizer is None:
            tokenizer = load_tokenizer(cfg.tokenizer_path)

        device = dist_info.device
        use_cuda = device.type == "cuda"
        model, model_cfg = load_base_model(cfg.init_from, device)
        ref_model = copy.deepcopy(model).to(device=device, dtype=torch.bfloat16 if use_cuda else torch.float32).eval()
        ref_model.requires_grad_(False)

        optimizer = build_optimizer(model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)

        start_step = 0
        if cfg.checkpoint.resume_from:
            ckpt = load_checkpoint(cfg.checkpoint.resume_from, model, optimizer, scheduler)
            start_step = int(ckpt["step"])

        if dataset is None:
            pairs = load_dpo_dataset(cfg, tokenizer)
        elif dataset and "chosen_ids" not in dataset[0]:
            pairs = load_dpo_dataset(
                cfg, tokenizer, max_length=cfg.max_length, max_prompt_length=cfg.max_prompt_length, examples=dataset
            )
        else:
            pairs = dataset
        if not pairs:
            raise ValueError("DPO dataset is empty.")

        rng = random.Random(cfg.seed + dist_info.rank)
        save_cfg = {**to_dict(cfg), "model": to_dict(model_cfg)}
        model.train()
        last_metrics: dict[str, float] = {}

        for step in range(start_step + 1, cfg.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            acc = {"loss": 0.0, "reward_acc": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}

            for _ in range(cfg.grad_accum_steps):
                batch_pairs = [rng.choice(pairs) for _ in range(cfg.batch_size)]
                seqs: list[tuple[Sequence[int], int]] = []
                for ex in batch_pairs:
                    plen = int(ex["prompt_len"])
                    seqs.append((ex["chosen_ids"][: model_cfg.max_seq_len], plen))
                    seqs.append((ex["rejected_ids"][: model_cfg.max_seq_len], plen))

                # Pack chosen (even) and rejected (odd) completions together for one fused forward pass.
                packed = pack_completion_sequences(seqs, tokenizer.bos_id, device)
                with torch.no_grad():
                    ref_logps = packed_sequence_logprobs(ref_model, packed, tokenizer.bos_id, use_cuda)
                pi_logps = packed_sequence_logprobs(model, packed, tokenizer.bos_id, use_cuda)

                loss, stats = compute_dpo_loss(
                    pi_logps[0::2], pi_logps[1::2], ref_logps[0::2], ref_logps[1::2], cfg.beta, cfg.label_smoothing
                )
                (loss / cfg.grad_accum_steps).backward()

                acc["loss"] += float(loss.detach().item()) / cfg.grad_accum_steps
                for k, v in stats.items():
                    acc[k] += v / cfg.grad_accum_steps

            grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip).item())
                if cfg.optim.grad_clip > 0
                else 0.0
            )
            optimizer.step()
            scheduler.step(step)

            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                last_metrics = {**acc, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0]}
                logger.log(last_metrics, step=step)

            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(
                    cfg.checkpoint.dir,
                    model,
                    optimizer,
                    scheduler,
                    step,
                    save_cfg,
                    keep_last_n=cfg.checkpoint.keep_last_n,
                )

        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        logger.finish()
        cleanup_distributed()

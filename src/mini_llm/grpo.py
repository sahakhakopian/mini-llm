from __future__ import annotations

from contextlib import nullcontext
import copy
import random
import re
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from mini_llm.config import GRPOConfig, to_dict
from mini_llm.data import load_rlvr_dataset
from mini_llm.dpo import pack_completion_sequences, pack_masked_completion_sequences, packed_token_logprobs
from mini_llm.envs import (
    AutoRLEnv,
    EnvStep,
    NeMoGymEnv,
    OpenEnvClient,
    RLEnvironment,
    VerifiersEnv,
    build_env,
    extract_python_code,
    parse_tool_calls,
    run_python_sandbox,
    verify_code_solution,
)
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

__all__ = [
    "AutoRLEnv",
    "EnvStep",
    "RLEnvironment",
    "VerifiersEnv",
    "build_chat_prompt_ids",
    "build_env",
    "collect_rollouts",
    "compute_grpo_loss",
    "compute_reward",
    "extract_answer",
    "extract_python_code",
    "format_reward",
    "generate_agentic_rollouts",
    "generate_env_rollouts",
    "generate_rollouts",
    "pack_masked_completion_sequences",
    "packed_token_logprobs",
    "parse_tool_calls",
    "run_python_sandbox",
    "train_grpo",
    "verify_code_solution",
]

_packed_token_logprobs = packed_token_logprobs
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth, start = 0, idx + len("\\boxed{")
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def _normalize_answer(ans: str) -> str:
    s = ans.strip().strip("$").replace(",", "").strip()
    try:
        val = float(s)
        return str(int(val)) if val.is_integer() else f"{val:g}"
    except ValueError:
        return s.lower()


def extract_answer(text: str) -> str:
    body = text.split("</think>")[-1] if "</think>" in text else text
    if (boxed := _extract_boxed(body)) is not None:
        return boxed
    if "####" in body:
        return body.split("####")[-1].strip()
    nums = _NUM_RE.findall(body)
    return nums[-1] if nums else body.strip()


def format_reward(completion: str) -> float:
    start, end = completion.find("<think>"), completion.find("</think>")
    return 1.0 if (start != -1 and end != -1 and start < end and completion[end + 8 :].strip()) else 0.0


def compute_reward(
    completion: str,
    answer: str | dict[str, Any],
    reward_type: str = "math",
    timeout_s: float = 2.0,
) -> float:
    ex = answer if isinstance(answer, dict) else {"answer": str(answer), "task_type": "math"}
    rtype = ex.get("task_type", "math") if reward_type == "auto" else reward_type
    fmt = format_reward(completion)
    if rtype == "format":
        return fmt
    if rtype == "code" and ex.get("tests"):
        passed = verify_code_solution(completion, ex["tests"], str(ex.get("test_setup_code") or ""), timeout_s)
        return 0.2 * fmt + 0.8 * passed

    pred = _normalize_answer(extract_answer(completion))
    gold = _normalize_answer(str(ex.get("answer", "")))
    exact = 1.0 if (pred and pred == gold) else 0.0
    return exact if rtype == "exact" else (0.2 * fmt + 0.8 * exact)


def build_chat_prompt_ids(
    tokenizer: BPETokenizer | TiktokenTokenizer,
    example: dict[str, Any],
    env: RLEnvironment | None = None,
    enable_thinking: bool = False,
) -> list[int]:
    """Build ChatML prompt token IDs combining optional system/environment prompts."""
    sys_parts = [p for p in (str(example.get("system") or ""), env.system_prompt() if env is not None else "") if p]
    msgs: list[dict[str, str]] = []
    if sys_parts:
        msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})
    msgs.append({"role": "user", "content": str(example["prompt"])})
    pids, _ = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=enable_thinking)
    return pids


def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(probs, dim=-1) - probs > top_p
        probs = F.softmax(sorted_logits.masked_fill(remove, float("-inf")), dim=-1)
        return sorted_idx.gather(-1, torch.multinomial(probs, num_samples=1)).squeeze(-1)
    return torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(-1)


class _RolloutKVCache:
    def __init__(
        self,
        n_layers: int,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        loom_d_k: int = 0,
    ) -> None:
        self.block_size = block_size
        shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.loom_m_cache = (
            [torch.zeros((num_blocks, block_size, loom_d_k, head_dim), device=device, dtype=dtype) for _ in range(n_layers)]
            if loom_d_k > 0
            else None
        )

    def write_loom_m(self, layer_idx: int, M: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        if self.loom_m_cache is None:
            return
        slots = slot_mapping.to(torch.int64)
        self.loom_m_cache[layer_idx][slots // self.block_size, slots % self.block_size] = M.to(self.loom_m_cache[layer_idx].dtype)

    def get_prev_loom_m(self, layer_idx: int, slot_mapping: torch.Tensor) -> torch.Tensor:
        ps = (slot_mapping.to(torch.int64) - 1).clamp_min(0)
        return self.loom_m_cache[layer_idx][ps // self.block_size, ps % self.block_size]


@torch.no_grad()
def generate_rollouts(
    model: Transformer,
    prompts_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    bos_id: int,
    stop_ids: Sequence[int],
    device: torch.device,
) -> list[list[int]]:
    n_seqs = len(prompts_ids)
    if n_seqs == 0 or max_new_tokens <= 0:
        return [[] for _ in range(n_seqs)]

    was_training = model.training
    model.eval()
    use_cuda = device.type == "cuda"
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else nullcontext
    cfg = model.cfg

    trimmed = [list(p[: max(1, cfg.max_seq_len - max_new_tokens)]) for p in prompts_ids]
    block_size = 16
    max_total_len = min(cfg.max_seq_len, max(len(p) for p in trimmed) + max_new_tokens)
    blocks_per_seq = (max_total_len + block_size - 1) // block_size
    kv = _RolloutKVCache(
        n_layers=cfg.n_layers,
        num_blocks=n_seqs * blocks_per_seq,
        block_size=block_size,
        n_kv_heads=model.kv_heads,
        head_dim=model.head_dim,
        device=device,
        dtype=torch.bfloat16 if use_cuda else torch.float32,
        loom_d_k=cfg.loom_d_k if cfg.use_loom else 0,
    )
    block_tables = torch.arange(n_seqs * blocks_per_seq, device=device, dtype=torch.int32).view(n_seqs, blocks_per_seq)

    total = sum(len(p) for p in trimmed)
    in_ids = torch.empty(total, dtype=torch.int64)
    pos_ids = torch.empty(total, dtype=torch.int64)
    prev_ids = torch.empty(total, dtype=torch.int64)
    prefill_slots = torch.empty(total, dtype=torch.int64)
    cu_seqlens = torch.zeros(n_seqs + 1, dtype=torch.int32)

    offset = max_p = 0
    for i, p in enumerate(trimmed):
        n = len(p)
        t = torch.as_tensor(p, dtype=torch.int64)
        in_ids[offset : offset + n] = t
        pos_ids[offset : offset + n] = torch.arange(n, dtype=torch.int64)
        prev_ids[offset] = bos_id
        if n > 1:
            prev_ids[offset + 1 : offset + n] = t[:-1]
        base = i * blocks_per_seq * block_size
        prefill_slots[offset : offset + n] = torch.arange(base, base + n, dtype=torch.int64)
        offset += n
        cu_seqlens[i + 1] = offset
        max_p = max(max_p, n)

    in_ids, pos_ids, prev_ids, prefill_slots, cu_seqlens = (
        x.to(device) for x in (in_ids, pos_ids, prev_ids, prefill_slots, cu_seqlens)
    )

    with amp_ctx():
        logits = model(
            input_ids=in_ids,
            position_ids=pos_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_p,
            prev_token_ids=prev_ids,
            kv_cache=kv,
            slot_mapping=prefill_slots,
            is_decode=False,
            bos_id=bos_id,
        )

    last_idx = cu_seqlens[1:].long() - 1
    next_tok = _sample_top_p(logits[last_idx], temperature, top_p)
    prev_tok = in_ids[last_idx]
    cur_lens = torch.tensor([len(p) for p in trimmed], device=device, dtype=torch.int64)
    base_slots = torch.arange(n_seqs, device=device, dtype=torch.int64) * (blocks_per_seq * block_size)
    stop_set = set(stop_ids)

    completions: list[list[int]] = [[] for _ in range(n_seqs)]
    finished = [False] * n_seqs

    for step in range(max_new_tokens):
        for i, tok in enumerate(next_tok.tolist()):
            if not finished[i]:
                completions[i].append(tok)
                if tok in stop_set:
                    finished[i] = True
        if all(finished) or step == max_new_tokens - 1:
            break

        dec_pos = cur_lens.clamp(max=max_total_len - 1)
        with amp_ctx():
            dec_logits = model(
                input_ids=next_tok,
                position_ids=dec_pos,
                prev_token_ids=prev_tok,
                kv_cache=kv,
                slot_mapping=base_slots + dec_pos,
                block_tables=block_tables,
                context_lens=(dec_pos + 1).to(torch.int32),
                is_decode=True,
                bos_id=bos_id,
            )
        prev_tok = next_tok
        next_tok = _sample_top_p(dec_logits, temperature, top_p)
        cur_lens = cur_lens + 1

    if was_training:
        model.train()
    return completions


@torch.no_grad()
def generate_env_rollouts(
    model: Transformer,
    tokenizer: BPETokenizer | TiktokenTokenizer,
    prompts_ids: Sequence[Sequence[int]],
    env: RLEnvironment,
    examples: Sequence[dict[str, Any]] | None = None,
    max_new_tokens: int = 256,
    max_turns: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device | None = None,
) -> tuple[list[list[int]], list[list[int]], list[str], list[float | None], int]:
    """Multi-turn agentic rollout loop; masks all prompt and observation tokens (`loss_mask == 0`)."""
    n = len(prompts_ids)
    dev = device if device is not None else next(model.parameters()).device
    max_seq_len = model.cfg.max_seq_len
    ex_list = list(examples) if examples is not None else [{} for _ in range(n)]

    # Reserve generation headroom on long prompts so generate_rollouts never silently truncates prefixes.
    max_init_prompt = max(1, max_seq_len - min(max_new_tokens, max(16, max_seq_len // 2)))
    full_ids = [list(p[:max_init_prompt]) for p in prompts_ids]
    loss_masks = [[0] * len(p) for p in full_ids]
    gen_texts = ["" for _ in range(n)]
    step_rewards = [0.0] * n
    has_step_reward = [False] * n
    env_rewards: list[float | None] = [None] * n
    total_env_steps = 0

    stop_ids = (tokenizer.im_end_id, tokenizer.eos_id, tokenizer.tool_call_end_id)
    tokens_per_turn = max(16, max_new_tokens // max(1, max_turns))
    ep_envs = [env.clone() for _ in range(n)]

    try:
        active: list[int] = []
        for i in range(n):
            rstep = ep_envs[i].reset(ex_list[i])
            if rstep.reward != 0.0 or rstep.info.get("has_reward"):
                step_rewards[i] += float(rstep.reward)
                has_step_reward[i] = True
            if (init_obs := rstep.observation.strip()):
                obs_text = init_obs if "<tool_response>" in init_obs else f"<tool_response>\n{init_obs}\n</tool_response>\n"
                room = max(0, max_init_prompt - len(full_ids[i]))
                if room > 4:
                    obs_ids = tokenizer.encode(obs_text)[:room]
                    full_ids[i].extend(obs_ids)
                    loss_masks[i].extend([0] * len(obs_ids))
            if not rstep.done:
                active.append(i)

        for turn in range(max(1, max_turns)):
            active = [i for i in active if len(full_ids[i]) < max_seq_len]
            if not active:
                break
            turn_budget = min(tokens_per_turn, max_seq_len - max(len(full_ids[i]) for i in active))
            if turn_budget <= 0:
                break
            comps = generate_rollouts(
                model, [full_ids[i] for i in active], turn_budget, temperature, top_p, tokenizer.bos_id, stop_ids, dev
            )
            next_active: list[int] = []
            for idx, comp in zip(active, comps):
                comp = comp[: max(0, max_seq_len - len(full_ids[idx]))]
                full_ids[idx].extend(comp)
                loss_masks[idx].extend([1] * len(comp))
                turn_text = tokenizer.decode(comp, skip_special_tokens=False)
                gen_texts[idx] += turn_text
                if not comp:
                    continue

                sres = ep_envs[idx].step(turn_text)
                if sres.reward != 0.0 or sres.info.get("has_reward"):
                    step_rewards[idx] += float(sres.reward)
                    has_step_reward[idx] = True
                total_env_steps += int(sres.info.get("tool_calls", 1 if sres.observation else 0))

                ended = comp[-1] in (tokenizer.im_end_id, tokenizer.eos_id) and not parse_tool_calls(turn_text)
                if sres.done or turn == max_turns - 1 or ended or not sres.observation.strip():
                    continue

                obs = sres.observation.strip()
                obs = obs if "<tool_response>" in obs else f"<tool_response>\n{obs}\n</tool_response>"
                tool_turn = f"<|im_end|>\n<|im_start|>tool\n{obs}<|im_end|>\n<|im_start|>assistant\n"
                room = max(0, max_seq_len - len(full_ids[idx]))
                # Mask environment tool responses (loss_mask == 0) so gradients only flow through model tokens.
                if room > 4:
                    tids = tokenizer.encode(tool_turn)[:room]
                    full_ids[idx].extend(tids)
                    loss_masks[idx].extend([0] * len(tids))
                    gen_texts[idx] += tool_turn
                    next_active.append(idx)
            active = next_active

        for i in range(n):
            verified = ep_envs[i].verify(gen_texts[i], ex_list[i])
            env_rewards[i] = float(verified) if verified is not None else (float(step_rewards[i]) if has_step_reward[i] else None)
    finally:
        for ep_env in ep_envs:
            if ep_env is not env:
                ep_env.close()

    return full_ids, loss_masks, gen_texts, env_rewards, total_env_steps


generate_agentic_rollouts = generate_env_rollouts


@torch.no_grad()
def collect_rollouts(
    model: Transformer,
    tokenizer: BPETokenizer | TiktokenTokenizer,
    prompts_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    env: RLEnvironment | None = None,
    examples: Sequence[dict[str, Any]] | None = None,
    max_turns: int = 4,
) -> tuple[list[tuple[list[int], list[int]]], list[str], list[float | None], int]:
    """Run either multi-turn env rollouts or single-turn generation, returning `(full_ids, mask)` pairs."""
    if env is not None:
        f_ids, masks, texts, rewards, steps = generate_env_rollouts(
            model, tokenizer, prompts_ids, env, examples, max_new_tokens, max_turns, temperature, top_p, device
        )
        return list(zip(f_ids, masks)), texts, rewards, steps

    max_seq_len = model.cfg.max_seq_len
    trimmed = [list(p[: max(1, max_seq_len - max_new_tokens)]) for p in prompts_ids]
    comps = generate_rollouts(
        model, trimmed, max_new_tokens, temperature, top_p, tokenizer.bos_id, (tokenizer.end_id, tokenizer.eos_id), device
    )
    seqs: list[tuple[list[int], list[int]]] = []
    texts = []
    for p, c in zip(trimmed, comps):
        c = list(c[: max(0, max_seq_len - len(p))])
        seqs.append((p + c, [0] * len(p) + [1] * len(c)))
        texts.append(tokenizer.decode(c, skip_special_tokens=False))
    return seqs, texts, [None] * len(seqs), 0


def compute_grpo_loss(
    pi_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    adv: torch.Tensor,
    seq_ids: torch.Tensor,
    valid: torch.Tensor,
    num_seqs: int,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.0,
    importance_sampling: str = "gspo",
) -> tuple[torch.Tensor, float, float]:
    """DAPO token-level loss + clip-higher with GSPO sequence-level or token-level importance ratios."""
    if not valid.any():
        return pi_logps.sum() * 0.0, 0.0, 0.0

    pi_v, old_v = pi_logps[valid], old_logps[valid]
    sids_v = seq_ids[valid]
    lo, hi = 1.0 - clip_eps_low, 1.0 + clip_eps_high

    if importance_sampling == "gspo":
        # GSPO: length-normalized geometric-mean sequence ratio with DAPO token-level weighting.
        seq_lens = torch.zeros(num_seqs, device=pi_v.device, dtype=torch.float32)
        seq_lens.scatter_add_(0, sids_v, torch.ones_like(pi_v))
        seq_log_diff = torch.zeros(num_seqs, device=pi_v.device, dtype=torch.float32)
        seq_log_diff.scatter_add_(0, sids_v, pi_v - old_v)
        seq_ratio = torch.exp(seq_log_diff / seq_lens.clamp_min(1.0))
        seq_clipped = torch.clamp(seq_ratio, lo, hi)
        seq_pg = -torch.minimum(seq_ratio * adv, seq_clipped * adv)
        pg_loss = (seq_pg * seq_lens).sum() / seq_lens.sum().clamp_min(1.0)
        clipped_mask = ((seq_ratio < lo) | (seq_ratio > hi)).float()
        clip_frac = float(((clipped_mask * seq_lens).sum() / seq_lens.sum().clamp_min(1.0)).item())
    else:
        ratio = torch.exp(pi_v - old_v)
        adv_v = adv[sids_v]
        pg_loss = -torch.minimum(ratio * adv_v, torch.clamp(ratio, lo, hi) * adv_v).mean()
        clip_frac = float(((ratio < lo) | (ratio > hi)).float().mean().item())

    if kl_beta > 0.0 and ref_logps is not None:
        log_ratio = ref_logps[valid] - pi_v
        kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
        return pg_loss + kl_beta * kl, float(kl.detach().item()), clip_frac
    return pg_loss, 0.0, clip_frac


def train_grpo(
    cfg: GRPOConfig,
    dataset: list[dict] | None = None,
    tokenizer: BPETokenizer | TiktokenTokenizer | None = None,
    env: RLEnvironment | None = None,
) -> dict[str, Any]:
    dist_info = setup_distributed()
    set_seed(cfg.seed + dist_info.rank)
    logger = Logger.from_config(cfg.log, config=cfg, rank=dist_info.rank)
    owns_env = env is None

    try:
        if tokenizer is None:
            tokenizer = load_tokenizer(cfg.tokenizer_path)
        if env is None:
            env = build_env(cfg.env)

        device = dist_info.device
        use_cuda = device.type == "cuda"
        model, model_cfg = load_base_model(cfg.init_from, device)
        ref_model: Transformer | None = None
        if cfg.kl_beta > 0.0:
            ref_model = copy.deepcopy(model).to(device=device, dtype=torch.bfloat16 if use_cuda else torch.float32).eval()
            ref_model.requires_grad_(False)

        optimizer = build_optimizer(model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)

        start_step = 0
        if cfg.checkpoint.resume_from:
            ckpt = load_checkpoint(cfg.checkpoint.resume_from, model, optimizer, scheduler)
            start_step = int(ckpt["step"])

        if dataset is None and env is not None and not cfg.data.dataset_name:
            examples = env.load_tasks(max_tasks=cfg.data.max_docs)
            if not examples and isinstance(env, (OpenEnvClient, NeMoGymEnv)):
                examples = [{"prompt": "Solve the environment task.", "task_type": cfg.env.backend}]
        else:
            examples = load_rlvr_dataset(cfg, examples=dataset, env=env if dataset is None else None)
        if not examples:
            raise ValueError("GRPO dataset is empty.")

        rng = random.Random(cfg.seed + dist_info.rank)
        save_cfg = {**to_dict(cfg), "model": to_dict(model_cfg)}
        last_metrics: dict[str, float] = {}

        for step in range(start_step + 1, cfg.max_steps + 1):
            batch_ex = [rng.choice(examples) for _ in range(cfg.batch_size)]
            expanded_prompts, expanded_examples = [], []
            for ex in batch_ex:
                pids = build_chat_prompt_ids(tokenizer, ex, env=env, enable_thinking=cfg.enable_thinking)
                for _ in range(cfg.num_generations):
                    expanded_prompts.append(pids)
                    expanded_examples.append(ex)

            seqs, comp_texts, env_rewards, env_steps = collect_rollouts(
                model, tokenizer, expanded_prompts, cfg.max_new_tokens, cfg.temperature, cfg.top_p,
                device, env=env, examples=expanded_examples, max_turns=cfg.env.max_turns,
            )
            full_packed = pack_masked_completion_sequences(seqs, tokenizer.bos_id, device)
            mean_len = sum(sum(m) for _, m in seqs) / max(1, len(seqs))

            rewards_list = [
                float(r) if r is not None else compute_reward(txt, ex, cfg.reward_type, cfg.env.timeout_s)
                for txt, ex, r in zip(comp_texts, expanded_examples, env_rewards)
            ]
            # Normalize group-relative advantages within each prompt's `num_generations` rollouts.
            rewards = torch.tensor(rewards_list, device=device, dtype=torch.float32).view(cfg.batch_size, cfg.num_generations)
            mean_r = rewards.mean(dim=1, keepdim=True)
            std_r = rewards.std(dim=1, keepdim=True, unbiased=False) + 1e-6
            adv_all = ((rewards - mean_r) / std_r).reshape(-1)

            with torch.no_grad():
                old_all = packed_token_logprobs(model, full_packed, tokenizer.bos_id, use_cuda)
                ref_all = packed_token_logprobs(ref_model, full_packed, tokenizer.bos_id, use_cuda) if ref_model is not None else None
            cu = full_packed["cu_seqlens"].tolist()
            old_by_seq = [old_all[cu[i] : cu[i + 1]] for i in range(len(seqs))]
            ref_by_seq = [ref_all[cu[i] : cu[i + 1]] for i in range(len(seqs))] if ref_all is not None else None

            n_rollouts = len(seqs)
            mb_size = cfg.mini_batch_size if 0 < cfg.mini_batch_size < n_rollouts else n_rollouts
            n_iters = max(1, cfg.num_iterations)

            model.train()
            loss_sum, kl_sum, clip_sum, grad_norm, updates = 0.0, 0.0, 0.0, 0.0, 0
            for _ in range(n_iters):
                order = list(range(n_rollouts))
                if mb_size < n_rollouts:
                    rng.shuffle(order)
                for start in range(0, n_rollouts, mb_size):
                    idx = order[start : start + mb_size]
                    if len(idx) == n_rollouts and idx == list(range(n_rollouts)):
                        mb_packed, mb_old, mb_ref, mb_adv = full_packed, old_all, ref_all, adv_all
                    else:
                        mb_packed = pack_masked_completion_sequences([seqs[i] for i in idx], tokenizer.bos_id, device)
                        mb_old = torch.cat([old_by_seq[i] for i in idx], dim=0)
                        mb_ref = torch.cat([ref_by_seq[i] for i in idx], dim=0) if ref_by_seq is not None else None
                        mb_adv = adv_all[torch.tensor(idx, device=device, dtype=torch.int64)]

                    optimizer.zero_grad(set_to_none=True)
                    pi_logps = packed_token_logprobs(model, mb_packed, tokenizer.bos_id, use_cuda)
                    loss, kl_val, clip_val = compute_grpo_loss(
                        pi_logps, mb_old, mb_ref, mb_adv, mb_packed["seq_ids"], mb_packed["labels"] != -100,
                        int(mb_packed["num_seqs"]), cfg.clip_eps_low, cfg.clip_eps_high, cfg.kl_beta, cfg.importance_sampling,
                    )
                    loss.backward()
                    grad_norm = (
                        float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip).item())
                        if cfg.optim.grad_clip > 0
                        else 0.0
                    )
                    optimizer.step()
                    loss_sum += float(loss.detach().item())
                    kl_sum += kl_val
                    clip_sum += clip_val
                    updates += 1

            scheduler.step(step)

            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                last_metrics = {
                    "loss": loss_sum / max(1, updates),
                    "reward": float(rewards.mean().item()),
                    "completion_len": float(mean_len),
                    "kl": kl_sum / max(1, updates),
                    "clip_frac": clip_sum / max(1, updates),
                    "grad_norm": grad_norm,
                    "lr": scheduler.get_last_lr()[0],
                }
                if env is not None:
                    last_metrics["env_steps"] = float(env_steps)
                logger.log(last_metrics, step=step)

            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(
                    cfg.checkpoint.dir, model, optimizer, scheduler, step, save_cfg, keep_last_n=cfg.checkpoint.keep_last_n
                )

        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        if owns_env and env is not None:
            env.close()
        logger.finish()
        cleanup_distributed()

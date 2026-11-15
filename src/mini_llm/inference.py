from __future__ import annotations

import itertools
import threading
import time
from typing import Any, Callable, Iterator, Literal

import torch
import torch.nn as nn
import yaml

from mini_llm.config import ModelConfig, ServeConfig, from_dict
from mini_llm.kernels import quantize_fp4, quantize_fp8, triton_fp4_linear, triton_fp8_linear
from mini_llm.model import Transformer, _is_sliding_layer
from mini_llm.tokenizer import load_tokenizer
from mini_llm.train_utils import _resolve_load_dir, load_checkpoint

# Keep embeddings and output head in full precision for numerical stability.
_QUANT_SKIP = ("tok_embed", "bigram_embed", "lm_head")


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        sliding_window: int = -1,
        all_sliding: bool = False,
        loom_d_k: int = 0,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = _default_device() if device is None else torch.device(device)
        self.dtype = dtype
        self.sliding_window = sliding_window
        self.all_sliding = all_sliding
        self.loom_d_k = loom_d_k

        kv_shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k_cache = [torch.empty(kv_shape, device=self.device, dtype=dtype) for _ in range(num_layers)]
        self.v_cache = [torch.empty(kv_shape, device=self.device, dtype=dtype) for _ in range(num_layers)]
        self.loom_m_cache: list[torch.Tensor] | None = (
            [torch.zeros((num_blocks, block_size, loom_d_k, head_dim), device=self.device, dtype=dtype) for _ in range(num_layers)]
            if loom_d_k > 0
            else None
        )
        # Predecessor physical slot per slot so Loom MShift can read M[t-1] across paged blocks.
        self.prev_slot = torch.zeros(num_blocks * block_size, device=self.device, dtype=torch.int64)
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.block_tables: dict[int, list[int]] = {}
        self.context_lens: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def allocate(self, seq_id: int, num_tokens: int) -> torch.Tensor:
        cur_len = self.context_lens.get(seq_id, 0)
        new_len = cur_len + num_tokens
        table = self.block_tables.setdefault(seq_id, [])
        add_blocks = (new_len + self.block_size - 1) // self.block_size - len(table)
        if add_blocks > len(self.free_blocks):
            raise RuntimeError(f"Out of KV cache blocks: need {add_blocks}, free {len(self.free_blocks)}")
        for _ in range(add_blocks):
            table.append(self.free_blocks.pop())

        # Map logical token positions to physical KV slots: block_id * block_size + offset.
        bs = self.block_size
        slots = [table[pos // bs] * bs + (pos % bs) for pos in range(cur_len, new_len)]
        if self.loom_m_cache is not None and slots:
            # Record each slot's predecessor so Loom MShift reads M[t-1] across non-contiguous blocks.
            prev = [table[(pos - 1) // bs] * bs + ((pos - 1) % bs) if pos > 0 else slots[0] for pos in range(cur_len, new_len)]
            self.prev_slot[torch.tensor(slots, device=self.device, dtype=torch.int64)] = torch.tensor(
                prev, device=self.device, dtype=torch.int64
            )
        self.context_lens[seq_id] = new_len
        return torch.tensor(slots, device=self.device, dtype=torch.int32)

    def truncate(self, seq_id: int, new_len: int) -> None:
        if seq_id not in self.block_tables:
            return
        new_len = max(0, new_len)
        table = self.block_tables[seq_id]
        needed = (new_len + self.block_size - 1) // self.block_size if new_len > 0 else 0
        while len(table) > needed:
            if (blk := table.pop()) >= 0:
                self.free_blocks.append(blk)
        self.context_lens[seq_id] = new_len

    def evict_sliding_window(self, seq_id: int) -> int:
        if not self.all_sliding or self.sliding_window <= 0 or seq_id not in self.block_tables:
            return 0
        # Free blocks completely behind the sliding window; mark table entries -1 to avoid double-free.
        start_blk = max(0, self.context_lens.get(seq_id, 0) - self.sliding_window) // self.block_size
        table, evicted = self.block_tables[seq_id], 0
        for i in range(min(start_blk, len(table))):
            if table[i] >= 0:
                self.free_blocks.append(table[i])
                table[i] = -1
                evicted += 1
        return evicted

    def free(self, seq_id: int) -> None:
        table = self.block_tables.pop(seq_id, None)
        self.context_lens.pop(seq_id, None)
        if table is not None:
            self.free_blocks.extend(blk for blk in table if blk >= 0)

    def write(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        slots = slot_mapping.to(torch.int64)
        b_idx, b_off = slots // self.block_size, slots % self.block_size
        self.k_cache[layer_idx][b_idx, b_off] = k.to(self.dtype)
        self.v_cache[layer_idx][b_idx, b_off] = v.to(self.dtype)

    def write_loom_m(self, layer_idx: int, M: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        if self.loom_m_cache is not None:
            slots = slot_mapping.to(torch.int64)
            self.loom_m_cache[layer_idx][slots // self.block_size, slots % self.block_size] = M.to(self.dtype)

    def get_prev_loom_m(self, layer_idx: int, slot_mapping: torch.Tensor) -> torch.Tensor:
        ps = self.prev_slot[slot_mapping.to(torch.int64)]
        return self.loom_m_cache[layer_idx][ps // self.block_size, ps % self.block_size]

    def get_layer_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def get_block_tables(self, seq_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        max_blocks = max((len(self.block_tables[sid]) for sid in seq_ids), default=0)
        bt = torch.zeros((len(seq_ids), max_blocks), device=self.device, dtype=torch.int32)
        cl = torch.zeros((len(seq_ids),), device=self.device, dtype=torch.int32)
        for i, sid in enumerate(seq_ids):
            if tbl := self.block_tables[sid]:
                bt[i, : len(tbl)] = torch.tensor(tbl, device=self.device, dtype=torch.int32)
            cl[i] = self.context_lens[sid]
        return bt, cl


class _QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, qweight: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None


class FP4Linear(_QuantLinear):
    def __init__(self, in_features: int, out_features: int, qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 64, bias: torch.Tensor | None = None) -> None:
        super().__init__(in_features, out_features, qweight, scales, bias)
        self.group_size = group_size

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 64) -> FP4Linear:
        qw, sc = quantize_fp4(linear.weight.data, group_size=group_size)
        return cls(linear.in_features, linear.out_features, qw, sc, group_size=group_size, bias=linear.bias.data.clone() if linear.bias is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = triton_fp4_linear(x, self.qweight, self.scales, self.group_size)
        return out + self.bias if self.bias is not None else out


class FP8Linear(_QuantLinear):
    @classmethod
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        qw, sc = quantize_fp8(linear.weight.data)
        return cls(linear.in_features, linear.out_features, qw, sc, bias=linear.bias.data.clone() if linear.bias is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = triton_fp8_linear(x, self.qweight, self.scales)
        return out + self.bias if self.bias is not None else out


def _replace_linears(model: nn.Module, predicate: Callable[[nn.Linear], bool], converter: Callable[[nn.Linear], nn.Module]) -> nn.Module:
    def _walk(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            fqn = f"{prefix}.{name}" if prefix else name
            if any(tok in fqn for tok in _QUANT_SKIP):
                continue
            if isinstance(child, nn.Linear) and child.bias is None and predicate(child):
                setattr(module, name, converter(child))
            else:
                _walk(child, fqn)

    _walk(model)
    return model


def quantize_model_fp4(model: nn.Module, group_size: int = 64) -> nn.Module:
    return _replace_linears(model, lambda m: m.in_features % group_size == 0, lambda m: FP4Linear.from_linear(m, group_size=group_size))


def quantize_model_fp8(model: nn.Module) -> nn.Module:
    return _replace_linears(model, lambda m: min(m.in_features, m.out_features) >= 32, FP8Linear.from_linear)


def _logits_to_probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
    scaled = logits.float() / temperature
    if 0 < top_k < scaled.shape[-1]:
        scaled = torch.where(scaled < torch.topk(scaled, top_k).values[-1], float("-inf"), scaled)
    if 0.0 < top_p < 1.0:
        s_logits, s_idx = torch.sort(scaled, descending=True)
        s_probs = torch.softmax(s_logits, dim=-1)
        remove = (torch.cumsum(s_probs, dim=-1) - s_probs) > top_p
        remove[0] = False
        scaled = torch.empty_like(scaled).scatter_(0, s_idx, torch.where(remove, float("-inf"), s_logits))
    return torch.softmax(scaled, dim=-1)


def _sample_from_logits(logits: torch.Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0) -> int:
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    return int(torch.multinomial(_logits_to_probs(logits, temperature, top_p, top_k), num_samples=1).item())


class InferenceEngine:
    def __init__(
        self,
        model: Transformer,
        tokenizer: Any,
        kv_cache: PagedKVCache | None = None,
        use_speculative: bool = True,
        precision: Literal["bf16", "fp8", "fp4"] = "bf16",
        fp4_group_size: int = 64,
        kv_cache_blocks: int = 512,
        kv_block_size: int = 16,
        device: torch.device | str | None = None,
    ) -> None:
        if precision not in ("bf16", "fp8", "fp4"):
            raise ValueError(f"Unsupported precision {precision!r}; expected one of 'bf16', 'fp8', 'fp4'")
        self.device = _default_device() if device is None else torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = tokenizer
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.precision = precision
        if precision == "fp8":
            quantize_model_fp8(self.model)
        elif precision == "fp4":
            quantize_model_fp4(self.model, group_size=fp4_group_size)
        self.use_speculative = bool(use_speculative and self.model.cfg.mtp_steps > 0)

        cfg = self.model.cfg
        all_sliding = cfg.sliding_window > 0 and all(
            _is_sliding_layer(i, cfg.sliding_window_pattern, cfg.sliding_window) for i in range(cfg.n_layers)
        )
        self.kv_cache = kv_cache or PagedKVCache(
            num_layers=cfg.n_layers,
            num_blocks=kv_cache_blocks,
            block_size=kv_block_size,
            n_kv_heads=model.kv_heads,
            head_dim=cfg.dim // cfg.n_heads,
            device=self.device,
            dtype=self.dtype,
            sliding_window=cfg.sliding_window,
            all_sliding=all_sliding,
            loom_d_k=cfg.loom_d_k if cfg.use_loom else 0,
        )
        self._seq_counter = itertools.count(1)
        # Serialize requests sharing this PagedKVCache instance.
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: ServeConfig, device: torch.device | str | None = None) -> InferenceEngine:
        tokenizer = load_tokenizer(cfg.tokenizer_path)
        ckpt_dir = _resolve_load_dir(cfg.checkpoint_path)
        cfg_path = ckpt_dir / "config.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        model = Transformer(from_dict(ModelConfig, raw.get("model", raw) if isinstance(raw, dict) else {}))
        load_checkpoint(ckpt_dir, model)
        return cls(
            model=model,
            tokenizer=tokenizer,
            use_speculative=cfg.use_speculative,
            precision=cfg.precision,
            fp4_group_size=cfg.fp4_group_size,
            kv_cache_blocks=cfg.kv_cache_blocks,
            kv_block_size=cfg.kv_block_size,
            device=device,
        )

    def _t(self, vals: Any, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        return torch.tensor(vals, device=self.device, dtype=dtype)

    def _verify_drafts(self, v_logits: torch.Tensor, drafts: list[int], temperature: float, top_p: float, top_k: int) -> tuple[int, int]:
        """Lossless speculative verification (greedy exact match or rejection sampling)."""
        accepted = 0
        if temperature <= 0.0:
            for i, d_tok in enumerate(drafts):
                if (target := int(v_logits[i].argmax(dim=-1).item())) != d_tok:
                    return accepted, target
                accepted += 1
            return accepted, int(v_logits[len(drafts)].argmax(dim=-1).item())

        for i, d_tok in enumerate(drafts):
            p_i = _logits_to_probs(v_logits[i], temperature, top_p, top_k)
            if torch.rand((), device=self.device).item() < float(p_i[d_tok].item()):
                accepted += 1
            else:
                # Sample recovery token from residual distribution max(p - q, 0) where draft q is one-hot.
                p_res = p_i.clone()
                p_res[d_tok] = 0.0
                s = float(p_res.sum().item())
                return accepted, int(torch.multinomial(p_res / s, num_samples=1).item()) if s > 0.0 else d_tok
        return accepted, _sample_from_logits(v_logits[len(drafts)], temperature, top_p, top_k)

    @torch.inference_mode()
    def stream_generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_ids: set[int] | list[int] | None = None,
    ) -> Iterator[dict[str, Any]]:
        prompt_ids = prompt_ids or [self.tokenizer.bos_id]
        stop_set = set(stop_ids) if stop_ids is not None else {self.tokenizer.eos_id}
        max_seq_len = self.model.cfg.max_seq_len
        if len(prompt_ids) >= max_seq_len:
            prompt_ids = prompt_ids[-(max_seq_len - 1) :]

        seq_id = next(self._seq_counter)
        generated_ids: list[int] = []
        decoded_so_far, finish_reason = "", "length"
        total_proposed = total_accepted = 0
        t0 = time.perf_counter()

        def _emit(tok_id: int) -> dict[str, Any]:
            nonlocal decoded_so_far
            generated_ids.append(tok_id)
            full = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            delta, decoded_so_far = full[len(decoded_so_far) :], full
            return {"token_id": tok_id, "text": delta, "finished": False}

        with self._lock:
            try:
                L = len(prompt_ids)
                slots = self.kv_cache.allocate(seq_id, L)
                logits, hidden = self.model(
                    input_ids=self._t(prompt_ids),
                    position_ids=torch.arange(L, device=self.device, dtype=torch.int64),
                    cu_seqlens=self._t([0, L], torch.int32),
                    max_seqlen=L,
                    return_hidden=True,
                    kv_cache=self.kv_cache,
                    slot_mapping=slots,
                    is_decode=False,
                    bos_id=self.tokenizer.bos_id,
                )
                self.kv_cache.evict_sliding_window(seq_id)

                last_hidden, last_pos, prev_token = hidden[-1:], L - 1, prompt_ids[-1]
                next_tok = _sample_from_logits(logits[-1], temperature, top_p, top_k)
                if max_new_tokens > 0:
                    if next_tok in stop_set:
                        finish_reason = "stop"
                    else:
                        yield _emit(next_tok)

                while finish_reason != "stop" and len(generated_ids) < max_new_tokens and self.kv_cache.context_lens[seq_id] < max_seq_len - 1:
                    cur_ctx = self.kv_cache.context_lens[seq_id]
                    if self.use_speculative:
                        # Draft K tokens via MTP heads, verify all K+1 in one pass, then rewind KV on mismatch.
                        k_max = min(self.model.cfg.mtp_steps, max_seq_len - cur_ctx - 1, max_new_tokens - len(generated_ids))
                        if k_max <= 0:
                            break
                        draft_toks, _ = self.model.forward_mtp_draft(last_hidden, self._t([next_tok]), self._t([last_pos]))
                        drafts = draft_toks[0, :k_max].tolist()
                        total_proposed += len(drafts)

                        verify_list = [next_tok, *drafts]
                        M = len(verify_list)
                        slots = self.kv_cache.allocate(seq_id, M)
                        bt, cl = self.kv_cache.get_block_tables([seq_id])
                        v_logits, v_hidden = self.model(
                            input_ids=self._t(verify_list),
                            position_ids=torch.arange(cur_ctx, cur_ctx + M, device=self.device, dtype=torch.int64),
                            cu_seqlens=self._t([0, M], torch.int32),
                            max_seqlen=M,
                            prev_token_ids=self._t([prev_token, *verify_list[:-1]]),
                            return_hidden=True,
                            kv_cache=self.kv_cache,
                            slot_mapping=slots,
                            block_tables=bt,
                            context_lens=cl,
                            is_decode=False,
                            bos_id=self.tokenizer.bos_id,
                        )
                        accepted, bonus_tok = self._verify_drafts(v_logits, drafts, temperature, top_p, top_k)
                        total_accepted += accepted
                        self.kv_cache.truncate(seq_id, cur_ctx + 1 + accepted)
                        self.kv_cache.evict_sliding_window(seq_id)

                        for tok in (*drafts[:accepted], bonus_tok):
                            if len(generated_ids) >= max_new_tokens:
                                break
                            if tok in stop_set:
                                finish_reason = "stop"
                                break
                            yield _emit(tok)

                        last_hidden, last_pos, prev_token, next_tok = v_hidden[accepted : accepted + 1], cur_ctx + accepted, verify_list[accepted], bonus_tok
                    else:
                        slots = self.kv_cache.allocate(seq_id, 1)
                        bt, cl = self.kv_cache.get_block_tables([seq_id])
                        d_logits = self.model(
                            input_ids=self._t([next_tok]),
                            position_ids=self._t([cur_ctx]),
                            prev_token_ids=self._t([prev_token]),
                            kv_cache=self.kv_cache,
                            slot_mapping=slots,
                            block_tables=bt,
                            context_lens=cl,
                            is_decode=True,
                            bos_id=self.tokenizer.bos_id,
                        )
                        self.kv_cache.evict_sliding_window(seq_id)
                        prev_token, next_tok = next_tok, _sample_from_logits(d_logits[0], temperature, top_p, top_k)
                        if next_tok in stop_set:
                            finish_reason = "stop"
                            break
                        yield _emit(next_tok)
            finally:
                self.kv_cache.free(seq_id)

        dt = max(time.perf_counter() - t0, 1e-6)
        yield {
            "token_id": None, "text": "", "finished": True, "finish_reason": finish_reason,
            "prompt_tokens": len(prompt_ids), "completion_tokens": len(generated_ids),
            "tokens_per_second": len(generated_ids) / dt,
            "acceptance_rate": (total_accepted / total_proposed) if total_proposed > 0 else None,
            "draft_accepted": total_accepted, "draft_proposed": total_proposed, "generated_ids": generated_ids,
        }

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_ids: set[int] | list[int] | None = None,
    ) -> dict[str, Any]:
        chunks, final = [], {}
        for ev in self.stream_generate(prompt_ids, max_new_tokens, temperature, top_p, top_k, stop_ids):
            if ev["finished"]:
                final = ev
            else:
                chunks.append(ev["text"])
        return {
            "token_ids": final.get("generated_ids", []), "text": "".join(chunks),
            "finish_reason": final.get("finish_reason", "length"),
            "prompt_tokens": final.get("prompt_tokens", len(prompt_ids)),
            "completion_tokens": final.get("completion_tokens", 0),
            "tokens_per_second": final.get("tokens_per_second", 0.0),
            "acceptance_rate": final.get("acceptance_rate"),
        }

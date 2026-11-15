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



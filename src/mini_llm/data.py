from __future__ import annotations

import ast
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import queue
import random
import threading
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import torch

from mini_llm.tokenizer import BPETokenizer, TiktokenTokenizer, extract_row_text

_SENTINEL = object()
_ROLE_MAP = {
    "system": "system", "developer": "system",
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "model": "assistant", "bot": "assistant",
    "tool": "tool", "observation": "tool", "function": "tool",
}


class _RoundRobinMix:
    """Interleaved stream fallback when Hub configs/splits have differing schemas."""

    def __init__(self, datasets_list: list[Any], seed: int = 42, shuffle_buffer_size: int = 0) -> None:
        self.datasets_list, self.seed, self.shuffle_buffer_size = datasets_list, seed, shuffle_buffer_size

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        iters = [
            iter(d.shuffle(buffer_size=self.shuffle_buffer_size, seed=self.seed + i)
                 if self.shuffle_buffer_size > 0 and hasattr(d, "shuffle") else d)
            for i, d in enumerate(self.datasets_list)
        ]
        while iters:
            pos = rng.randrange(len(iters))
            try:
                yield next(iters[pos])
            except StopIteration:
                iters.pop(pos)


def _load_hf_splits(
    dataset_name: str, dataset_config: str | list[str] | None, split: str | list[str],
    streaming: bool = True, seed: int = 42, shuffle_buffer_size: int = 0,
):
    """Load a Hub dataset across 1+ configs and 1+ splits (None, list, comma-separated, or 'all')."""
    from datasets import get_dataset_config_names, get_dataset_split_names, interleave_datasets, load_dataset

    def _spec(val: str | list[str] | None, all_fn: Callable[[], list[str]]) -> list[str | None]:
        if isinstance(val, list):
            return [str(s).strip() for s in val if str(s).strip()] or [None]
        if isinstance(val, str) and (s := val.strip()):
            return list(all_fn()) if s.lower() == "all" else ([p.strip() for p in s.split(",") if p.strip()] if "," in s else [s])
        return [None]

    configs = _spec(dataset_config, lambda: get_dataset_config_names(dataset_name))
    if configs == [None]:
        try:
            avail = list(get_dataset_config_names(dataset_name))
        except Exception:
            avail = []
        if len(avail) > 1 and "default" not in avail:
            if len(avail) <= 16:
                configs = avail
            else:
                raise ValueError(f"Dataset {dataset_name!r} has {len(avail)} configs; set data.dataset_config explicitly.")

    sub_ds = [
        load_dataset(dataset_name, c, split=sp, streaming=streaming)
        for c in configs for sp in _spec(split, lambda c=c: get_dataset_split_names(dataset_name, c))
    ]
    shuf = lambda ds: ds.shuffle(buffer_size=shuffle_buffer_size, seed=seed) if streaming and shuffle_buffer_size > 0 else ds
    if len(sub_ds) == 1:
        return shuf(sub_ds[0])
    try:
        return shuf(interleave_datasets(sub_ds, seed=seed, stopping_strategy="all_exhausted"))
    except ValueError:
        # Fall back to round-robin streaming when Hub configs/splits have heterogeneous Arrow schemas.
        return _RoundRobinMix(sub_ds, seed=seed, shuffle_buffer_size=shuffle_buffer_size if streaming else 0)


def _open_hf(cfg, seed: int, streaming: bool | None = None):
    return _load_hf_splits(
        cfg.dataset_name, getattr(cfg, "dataset_config", None), getattr(cfg, "split", "train"),
        streaming=getattr(cfg, "streaming", True) if streaming is None else streaming,
        seed=seed, shuffle_buffer_size=getattr(cfg, "shuffle_buffer_size", 0),
    )



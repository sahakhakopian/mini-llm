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


def _unpack_doc(item: Any) -> tuple[Any, Any]:
    return (item[0], item[1]) if isinstance(item, tuple) and len(item) == 2 and not isinstance(item[0], (int, np.integer)) else (item, None)


def cache_documents(docs_iter: Iterable, cache_dir: str | Path, has_mask: bool = False) -> Path:
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets, total = [0], 0
    with ExitStack() as stack:
        f_tok = stack.enter_context(open(out_dir / "tokens.bin", "wb"))
        f_mask = stack.enter_context(open(out_dir / "masks.bin", "wb")) if has_mask else None
        for item in docs_iter:
            tokens, mask = item if has_mask else _unpack_doc(item)
            if len(tokens) == 0:
                continue
            arr = np.asarray(tokens, dtype=np.uint32)
            f_tok.write(arr.tobytes())
            if f_mask is not None:
                f_mask.write((np.ones(len(arr), dtype=np.uint8) if mask is None else np.asarray(mask, dtype=np.uint8)).tobytes())
            total += len(arr)
            offsets.append(total)
    np.save(out_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    return out_dir


class CachedDocumentDataset:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.offsets: np.ndarray = np.load(self.cache_dir / "offsets.npy")
        total, masks_path = (int(self.offsets[-1]) if len(self.offsets) else 0), self.cache_dir / "masks.bin"
        self.tokens = np.memmap(self.cache_dir / "tokens.bin", dtype=np.uint32, mode="r", shape=(total,)) if total > 0 else np.empty(0, dtype=np.uint32)
        self.masks = (np.memmap(masks_path, dtype=np.uint8, mode="r", shape=(total,)) if total > 0 else np.empty(0, dtype=np.uint8)) if masks_path.exists() else None

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray | None]:
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return np.array(self.tokens[s:e], dtype=np.int64), (np.array(self.masks[s:e], dtype=np.uint8) if self.masks is not None else None)

    def iter_documents(self, seed: int = 42, shuffle: bool = True, infinite: bool = True) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
        if (n := len(self)) == 0:
            return
        for epoch in itertools.count():
            indices = np.arange(n, dtype=np.int64)
            if shuffle:
                np.random.default_rng(seed + epoch).shuffle(indices)
            for idx in indices:
                yield self[int(idx)]
            if not infinite:
                break


def pack_documents(docs: Sequence[tuple[np.ndarray, np.ndarray | None]], bos_id: int, pin_memory: bool = False) -> dict[str, torch.Tensor | int]:
    total = sum(len(toks) for toks, _ in docs)
    input_ids, labels = np.empty(total, dtype=np.int64), np.full(total, -100, dtype=np.int64)
    position_ids, prev_token_ids = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
    cu_seqlens = np.zeros(len(docs) + 1, dtype=np.int32)
    offset = max_seqlen = 0
    for i, (toks, mask) in enumerate(docs):
        n, toks64 = len(toks), np.asarray(toks, dtype=np.int64)
        input_ids[offset : offset + n] = toks64
        position_ids[offset : offset + n] = np.arange(n, dtype=np.int64)
        # Reset prev_token_ids to bos_id at each doc boundary so bigram/Loom state never leaks across docs.
        prev_token_ids[offset] = bos_id
        if n > 1:
            prev_token_ids[offset + 1 : offset + n] = toks64[:-1]
            # Shift labels left by 1; final token stays -100 to prevent cross-document loss.
            labels[offset : offset + n - 1] = toks64[1:] if mask is None else np.where(np.asarray(mask, dtype=np.uint8)[1:] != 0, toks64[1:], -100)
        offset += n
        cu_seqlens[i + 1] = offset
        max_seqlen = max(max_seqlen, n)
    use_pin = pin_memory and torch.cuda.is_available()
    to_t = lambda arr: torch.from_numpy(arr).pin_memory() if use_pin else torch.from_numpy(arr)
    return {
        "input_ids": to_t(input_ids), "labels": to_t(labels), "position_ids": to_t(position_ids),
        "cu_seqlens": to_t(cu_seqlens), "max_seqlen": int(max_seqlen), "prev_token_ids": to_t(prev_token_ids),
    }


class AsyncPackedDataLoader:
    """Background-prefetched varlen sequence packer with zero padding tokens."""

    def __init__(
        self, doc_source: Iterable | Callable[[], Iterator], max_tokens_per_batch: int,
        bos_id: int, max_seq_len: int | None = None, num_prefetch: int = 4, pin_memory: bool = True,
    ) -> None:
        self.doc_source, self.max_tokens_per_batch, self.bos_id = doc_source, int(max_tokens_per_batch), int(bos_id)
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else None
        self.num_prefetch, self.pin_memory = max(1, int(num_prefetch)), pin_memory
        self._queue: queue.Queue = queue.Queue(maxsize=self.num_prefetch)
        self._stop, self._thread, self._exhausted = threading.Event(), None, False

    def _start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._exhausted = False
        self._queue = queue.Queue(maxsize=self.num_prefetch)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _put(self, item: object) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _worker(self) -> None:
        try:
            raw_iter = self.doc_source() if callable(self.doc_source) else iter(self.doc_source)
            batch_docs: list[tuple[np.ndarray, np.ndarray | None]] = []
            cur_len, limit = 0, self.max_tokens_per_batch
            for item in raw_iter:
                if self._stop.is_set():
                    return
                toks, mask = _unpack_doc(item)
                toks_arr = np.asarray(toks, dtype=np.int64)[: self.max_seq_len]
                mask_arr = np.asarray(mask, dtype=np.uint8)[: self.max_seq_len] if mask is not None else None
                if len(toks_arr) < 2:
                    continue
                # Truncate only the final doc to hit max_tokens_per_batch exactly (zero padding tokens).
                take = min(len(toks_arr), limit - cur_len)
                batch_docs.append((toks_arr[:take], mask_arr[:take] if mask_arr is not None else None))
                cur_len += take
                if cur_len == limit:
                    if not self._put(pack_documents(batch_docs, self.bos_id, pin_memory=self.pin_memory)):
                        return
                    batch_docs, cur_len = [], 0
            if batch_docs and not self._stop.is_set():
                self._put(pack_documents(batch_docs, self.bos_id, pin_memory=self.pin_memory))
        except BaseException as exc:
            self._put(exc)
        finally:
            self._put(_SENTINEL)

    def __iter__(self) -> AsyncPackedDataLoader:
        self.close()
        self._start()
        return self

    def __next__(self) -> dict[str, torch.Tensor | int]:
        if self._thread is None:
            self._start()
        if self._exhausted:
            raise StopIteration
        item = self._queue.get()
        if item is _SENTINEL or isinstance(item, BaseException):
            self._exhausted = True
            if isinstance(item, BaseException):
                raise item
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> AsyncPackedDataLoader:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _build_packed_loader(
    cfg, tokenizer: BPETokenizer | TiktokenTokenizer, mode: str,
    row_to_doc: Callable[[dict], tuple[np.ndarray, np.ndarray | None] | None],
    has_mask: bool, extra_key: dict[str, Any], seed: int, infinite: bool, pin_memory: bool,
) -> AsyncPackedDataLoader:
    cfg = getattr(cfg, "data", cfg)
    max_docs = getattr(cfg, "max_docs", None)

    def _iter_docs(inf: bool):
        for epoch in itertools.count():
            count = 0
            for row in _open_hf(cfg, seed=seed + epoch, streaming=True):
                if max_docs is not None and count >= max_docs:
                    break
                if (doc := row_to_doc(row)) is not None:
                    yield doc
                    count += 1
            if not inf:
                break

    if getattr(cfg, "streaming", True):
        source = lambda: _iter_docs(infinite)
    else:
        key = {
            "mode": mode, "dataset_name": cfg.dataset_name, "dataset_config": getattr(cfg, "dataset_config", None),
            "split": getattr(cfg, "split", "train"), "max_docs": max_docs, "vocab_size": tokenizer.vocab_size, **extra_key,
        }
        cache_dir = Path(getattr(cfg, "cache_dir", "data_cache")) / hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
        if not (cache_dir / "offsets.npy").exists():
            cache_documents(_iter_docs(False), cache_dir, has_mask=has_mask)
        cached = CachedDocumentDataset(cache_dir)
        source = lambda: cached.iter_documents(seed=seed, shuffle=True, infinite=infinite)
    return AsyncPackedDataLoader(
        source, cfg.max_tokens_per_batch, tokenizer.bos_id,
        max_seq_len=getattr(cfg, "max_seq_len", None), num_prefetch=getattr(cfg, "num_prefetch", 4), pin_memory=pin_memory,
    )


def build_pretrain_dataloader(
    cfg, tokenizer: BPETokenizer | TiktokenTokenizer, seed: int = 42, infinite: bool = True, pin_memory: bool = True,
) -> AsyncPackedDataLoader:
    data_cfg = getattr(cfg, "data", cfg)
    text_field = getattr(data_cfg, "text_field", "text")

    def _encode(row: dict) -> tuple[np.ndarray, None] | None:
        if not (text := extract_row_text(row, text_field)):
            return None
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        return (np.asarray(ids, dtype=np.int64), None) if len(ids) >= 2 else None

    return _build_packed_loader(data_cfg, tokenizer, "pretrain", _encode, False, {"text_field": text_field}, seed, infinite, pin_memory)



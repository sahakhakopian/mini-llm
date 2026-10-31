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


def _extract_content_and_thinking(raw: Any) -> tuple[str, str]:
    """Normalize string or content-block list into (text, thinking)."""
    if raw is None or isinstance(raw, str):
        return raw or "", ""
    if not isinstance(raw, list):
        return str(raw), ""
    texts, thinks = [], []
    for blk in raw:
        if isinstance(blk, str):
            texts.append(blk)
        elif isinstance(blk, dict):
            btype = str(blk.get("type", "")).lower()
            if btype in ("thinking", "reasoning"):
                if (t := blk.get("thinking") or blk.get("text") or blk.get("content")):
                    thinks.append(str(t))
            elif btype == "tool_use":
                texts.append(f"<tool_call>\n{json.dumps({'name': blk.get('name', ''), 'arguments': blk.get('input', {})}, ensure_ascii=False)}\n</tool_call>")
            elif btype == "tool_result":
                texts.append(f"<tool_response>\n{_extract_content_and_thinking(blk.get('content', ''))[0]}\n</tool_response>")
            elif (t := blk.get("text") or blk.get("content")):
                texts.append(str(t))
    return "\n".join(texts), "\n".join(thinks)


def _format_tool_calls(tool_calls: Any) -> str:
    """Serialize structured tool_calls into ChatML <tool_call> blocks."""
    items = [tool_calls] if isinstance(tool_calls, dict) else (tool_calls if isinstance(tool_calls, list) else [])
    blocks = []
    for tc in items:
        if not isinstance(tc, dict):
            continue
        fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
        if not (name := fn.get("name")):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        blocks.append(f"<tool_call>\n{json.dumps({'name': str(name), 'arguments': args}, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def _format_tool_system_prefix(tools: Any) -> str:
    """Format tool definitions into a <tools> system block."""
    if not tools:
        return ""
    raw = tools.strip() if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)
    return "" if not raw or raw in ("[]", "{}") else (raw if "<tools>" in raw else f"<tools>\n{raw}\n</tools>")


def _inject_tools(msgs: list[dict], tools: Any) -> list[dict]:
    if not (prefix := _format_tool_system_prefix(tools)):
        return msgs
    if msgs and msgs[0]["role"] == "system":
        if prefix not in msgs[0]["content"]:
            msgs[0] = {**msgs[0], "content": f"{msgs[0]['content']}\n\n{prefix}".strip()}
    else:
        msgs.insert(0, {"role": "system", "content": prefix})
    return msgs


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


def _normalize_message_list(raw_msgs: list[dict]) -> list[dict]:
    msgs: list[dict] = []
    for item in raw_msgs:
        if not isinstance(item, dict) or (role := _ROLE_MAP.get(str(item.get("role") or item.get("from") or "").lower())) is None:
            continue
        content, block_think = _extract_content_and_thinking(item["content"] if "content" in item else item.get("value", ""))
        if (tc_str := _format_tool_calls(item.get("tool_calls") or item.get("function_call"))):
            content = f"{content}\n{tc_str}".strip() if content else tc_str
        if role == "tool" and content and "<tool_response>" not in content:
            hdr = f"[{item['name']}] " if item.get("name") else ""
            content = f"<tool_response>\n{hdr}{content}\n</tool_response>"
        msg: dict[str, Any] = {"role": role, "content": content}
        if (thinking := item.get("thinking") or item.get("reasoning_content") or item.get("thought") or item.get("reasoning") or block_think):
            msg["thinking"] = str(thinking)
        if item.get("loss") is False:
            msg["loss"] = False
        msgs.append(msg)
    return msgs


def normalize_sft_example(example: dict) -> list[dict]:
    """Normalize standard Hub SFT rows (messages, ShareGPT, instruction/prompt/question pairs) to ChatML."""
    for key in ("messages", "conversations"):
        if isinstance(example.get(key), list):
            return _inject_tools(_normalize_message_list(example[key]), example.get("tools"))
    msgs: list[dict] = [{"role": "system", "content": str(example["system"])}] if example.get("system") else []
    pairs = (("instruction", ("output", "response")), ("prompt", ("response", "completion", "output")),
             ("question", ("answer", "response")), ("input", ("output",)))
    for q_key, a_keys in pairs:
        if q_key in example and (a_key := next((k for k in a_keys if k in example), None)):
            user_text = f"{example[q_key]}\n\n{example['input']}" if q_key == "instruction" and example.get("input") else str(example[q_key])
            asst: dict[str, Any] = {"role": "assistant", "content": str(example[a_key])}
            if (thinking := example.get("thinking") or example.get("reasoning_content")):
                asst["thinking"] = str(thinking)
            msgs.extend([{"role": "user", "content": user_text}, asst])
            return _inject_tools(msgs, example.get("tools"))
    raise ValueError(f"Unsupported SFT example keys: {list(example.keys())}")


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


def build_sft_dataloader(
    cfg, tokenizer: BPETokenizer | TiktokenTokenizer, enable_thinking: bool = True, seed: int = 42, infinite: bool = True, pin_memory: bool = True,
) -> AsyncPackedDataLoader:
    data_cfg = getattr(cfg, "data", cfg)

    def _encode(row: dict) -> tuple[np.ndarray, np.ndarray] | None:
        if not (messages := normalize_sft_example(row)):
            return None
        ids, labels = tokenizer.apply_chat_template(messages, add_generation_prompt=False, enable_thinking=enable_thinking)
        return (np.asarray(ids, dtype=np.int64), np.asarray([1 if l != -100 else 0 for l in labels], dtype=np.uint8)) if len(ids) >= 2 else None

    return _build_packed_loader(data_cfg, tokenizer, "sft", _encode, True, {"enable_thinking": enable_thinking}, seed, infinite, pin_memory)


def _extract_dpo_triplet(row: dict) -> tuple[list[dict] | str, str, str]:
    chosen, rejected = row.get("chosen", row.get("accepted")), row.get("rejected")
    if chosen is None or rejected is None:
        raise ValueError(f"Unsupported DPO example format: {list(row.keys())}")
    tools = row.get("tools")
    if isinstance(chosen, list) and isinstance(rejected, list):
        c_msgs, r_msgs = _normalize_message_list(chosen), _normalize_message_list(rejected)
        fmt = lambda m: f"<think>\n{m['thinking']}\n</think>\n{m['content']}" if m.get("thinking") else m["content"]
        return _inject_tools(c_msgs[:-1], tools), fmt(c_msgs[-1]), fmt(r_msgs[-1])
    if (prompt_val := row.get("prompt", row.get("question", row.get("input")))) is not None:
        if isinstance(prompt_val, list):
            return _inject_tools(_normalize_message_list(prompt_val), tools), str(chosen), str(rejected)
        return (_inject_tools([{"role": "user", "content": str(prompt_val)}], tools) if tools else str(prompt_val)), str(chosen), str(rejected)
    marker = "\n\nAssistant:"
    if isinstance(chosen, str) and isinstance(rejected, str) and marker in chosen and marker in rejected:
        ci, ri = chosen.rfind(marker) + len(marker), rejected.rfind(marker) + len(marker)
        return chosen[:ci], chosen[ci:].strip(), rejected[ri:].strip()
    raise ValueError(f"Unsupported DPO example format: {list(row.keys())}")


def load_dpo_dataset(
    cfg, tokenizer: BPETokenizer | TiktokenTokenizer, max_length: int = 1024, max_prompt_length: int = 512,
    enable_thinking: bool = False, examples: Iterable[dict] | None = None,
) -> list[dict]:
    if examples is None:
        data_cfg = getattr(cfg, "data", cfg)
        max_length, max_prompt_length = getattr(cfg, "max_length", max_length), getattr(cfg, "max_prompt_length", max_prompt_length)
        ds, max_docs = _open_hf(data_cfg, seed=getattr(cfg, "seed", 42)), getattr(data_cfg, "max_docs", None)
        rows = itertools.islice(ds, max_docs) if max_docs is not None else ds
    else:
        rows = examples

    dataset: list[dict] = []
    for row in rows:
        prompt, chosen_text, rejected_text = _extract_dpo_triplet(row)
        prompt_msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        # Avoid duplicating <think> in the prompt when chosen already contains an explicit <think> block.
        prompt_ids, _ = tokenizer.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, enable_thinking=enable_thinking and "<think>" not in chosen_text
        )
        prompt_ids = prompt_ids[:max_prompt_length]
        dataset.append({
            "prompt": tokenizer.decode(prompt_ids, skip_special_tokens=False) if isinstance(prompt, list) else str(prompt),
            "chosen": chosen_text, "rejected": rejected_text, "prompt_ids": prompt_ids, "prompt_len": len(prompt_ids),
            "chosen_ids": (prompt_ids + tokenizer.encode(chosen_text) + [tokenizer.end_id])[:max_length],
            "rejected_ids": (prompt_ids + tokenizer.encode(rejected_text) + [tokenizer.end_id])[:max_length],
        })
    return dataset


def _normalize_math_answer(raw: str) -> str:
    if "####" in raw:
        return raw.split("####")[-1].strip()
    if "\\boxed{" in raw:
        # Track brace depth from the last \boxed{ so nested LaTeX expressions parse intact.
        start, depth = raw.rfind("\\boxed{") + len("\\boxed{"), 1
        for i in range(start, len(raw)):
            depth += (raw[i] == "{") - (raw[i] == "}")
            if depth == 0:
                return raw[start:i].strip()
    return raw.strip()


def _parse_tests(raw: Any) -> list[Any]:
    if isinstance(raw, str):
        if not (s := raw.strip()):
            return []
        for parser in (json.loads, ast.literal_eval):
            try:
                raw = parser(s)
                break
            except Exception:
                pass
        else:
            return [s]
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for k in ("test_cases", "tests"):
            if isinstance(raw.get(k), list):
                return raw[k]
        if isinstance(raw.get("inputs"), list) and isinstance(raw.get("outputs"), list):
            return [{"type": "stdin_stdout", "input": str(i), "output": str(o)} for i, o in zip(raw["inputs"], raw["outputs"])]
    return []


def load_rlvr_dataset(cfg, examples: Iterable[dict] | None = None, env: Any = None) -> list[dict[str, Any]]:
    """Load generic verifiable RLVR tasks (math, code with tests, or environment tasks)."""
    if examples is None:
        data_cfg = getattr(cfg, "data", cfg)
        max_docs = getattr(data_cfg, "max_docs", None)
        if env is not None and hasattr(env, "load_tasks") and (env_tasks := env.load_tasks(max_tasks=max_docs)):
            return env_tasks
        ds_name = str(getattr(data_cfg, "dataset_name", "") or "")
        if ds_name and (local_path := Path(ds_name)).exists() and local_path.is_dir():
            from mini_llm.envs import HarborEnv

            if (harbor_tasks := HarborEnv(env_id=str(local_path)).load_tasks(max_tasks=max_docs)):
                return harbor_tasks
        ds = _open_hf(data_cfg, seed=getattr(cfg, "seed", 42))
        rows = itertools.islice(ds, max_docs) if max_docs is not None else ds
    else:
        rows = examples

    dataset: list[dict[str, Any]] = []
    for row in rows:
        if row.get("task_dir") or row.get("task_type") in ("harbor", "openenv", "nemo_gym", "env"):
            if (prompt := str(row.get("prompt") or row.get("instruction") or "").strip()):
                dataset.append({**row, "prompt": prompt, "task_type": row.get("task_type") or ("harbor" if row.get("task_dir") else "env")})
            continue
        raw_tests = next((row[k] for k in ("tests", "test_list", "verification_info") if row.get(k) is not None), None)
        if raw_tests is not None:
            prompt = row.get("prompt") or row.get("problem") or row.get("question") or row.get("text")
            if prompt and (tests := _parse_tests(raw_tests)):
                ans = row.get("solution") or row.get("code") or row.get("answer") or ""
                ans = ans[0] if isinstance(ans, list) and ans else ("" if isinstance(ans, list) else ans)
                dataset.append({
                    "prompt": str(prompt).strip(), "answer": str(ans).strip(), "tests": tests,
                    "test_setup_code": str(row.get("test_setup_code") or ""), "task_type": "code",
                })
            continue
        prompt = row.get("prompt") or row.get("question") or row.get("problem")
        raw_ans = next((row[k] for k in ("answer", "ground_truth", "solution") if row.get(k) is not None), None)
        if prompt is None and raw_ans is not None and isinstance(row.get("messages"), list):
            prompt = next(
                (str(m["content"]) for m in row["messages"]
                 if isinstance(m, dict) and str(m.get("role", "")).lower() in ("user", "human") and m.get("content")),
                None,
            )
        if prompt is not None and raw_ans is not None:
            dataset.append({"prompt": str(prompt).strip(), "answer": _normalize_math_answer(str(raw_ans)), "task_type": "math"})
    return dataset

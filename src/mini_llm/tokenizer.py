from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import re
from typing import Iterable, Sequence

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>", "<|eos|>", "<|pad|>",
    "<|im_start|>", "<|im_end|>",
    "<think>", "</think>",
    "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
PRETOKENIZE_RE = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
_FALLBACK_TEXT_FIELDS = ("text", "content", "code", "document")
_VALID_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})


def extract_row_text(row: dict, text_field: str = "text") -> str | None:
    """Return text from text_field or standard Hub text column fallbacks."""
    for key in (text_field, *_FALLBACK_TEXT_FIELDS):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _merge_pair(ids: list[int], a: int, b: int, new_id: int) -> list[int]:
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_prop(tok: str) -> property:
    return property(lambda self: self.special_tokens[tok])


class _BaseTokenizer:
    special_tokens_list: list[str]
    special_tokens: dict[str, int]
    id_to_special: dict[int, str]
    _special_re: re.Pattern[str]

    bos_id = _special_prop("<|bos|>")
    eos_id = _special_prop("<|eos|>")
    pad_id = _special_prop("<|pad|>")
    im_start_id = _special_prop("<|im_start|>")
    im_end_id = _special_prop("<|im_end|>")
    end_id = _special_prop("<|im_end|>")
    think_start_id = _special_prop("<think>")
    think_end_id = _special_prop("</think>")
    tool_call_start_id = _special_prop("<tool_call>")
    tool_call_end_id = _special_prop("</tool_call>")
    tool_resp_start_id = _special_prop("<tool_response>")
    tool_resp_end_id = _special_prop("</tool_response>")

    def _init_specials(self, special_tokens: Sequence[str], offset: int = 0) -> None:
        self.special_tokens_list = list(special_tokens)
        self.special_tokens = {tok: offset + i for i, tok in enumerate(self.special_tokens_list)}
        self.id_to_special = {offset + i: tok for i, tok in enumerate(self.special_tokens_list)}
        # Match longest special tokens first to avoid partial prefix splits.
        ordered = sorted(self.special_tokens_list, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")

    def _encode_chunk(self, chunk: str) -> Sequence[int]:
        raise NotImplementedError

    def _decode_chunk(self, ids: list[int]) -> str:
        raise NotImplementedError

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        out: list[int] = [self.bos_id] if add_bos else []
        if text:
            for chunk in self._special_re.split(text):
                if not chunk:
                    continue
                if (special_id := self.special_tokens.get(chunk)) is not None:
                    out.append(special_id)
                else:
                    out.extend(self._encode_chunk(chunk))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        parts, buf = [], []
        for raw in ids:
            idx = int(raw)
            if (special := self.id_to_special.get(idx)) is not None:
                if buf:
                    parts.append(self._decode_chunk(buf))
                    buf.clear()
                if not skip_special_tokens:
                    parts.append(special)
            else:
                buf.append(idx)
        if buf:
            parts.append(self._decode_chunk(buf))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: Sequence[dict],
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Format messages with strict ChatML and assistant-only loss masking."""
        nl_ids = self.encode("\n")
        input_ids: list[int] = [self.bos_id]
        labels: list[int] = [-100]

        for msg in messages:
            role = msg["role"]
            if role not in _VALID_CHAT_ROLES:
                raise ValueError(f"Unsupported chat role: {role!r}")
            content = msg.get("content") or ""
            thinking = msg.get("thinking") or ""

            header = [self.im_start_id, *self.encode(f"{role}\n")]
            input_ids.extend(header)
            labels.extend([-100] * len(header))

            if role == "assistant":
                # Supervise only assistant content/thinking + <|im_end|>; mask trailing \n and loss=False turns.
                if not enable_thinking and "<think>" in content:
                    content = _THINK_BLOCK_RE.sub("", content)
                turn_ids: list[int] = []
                if enable_thinking and thinking and "<think>" not in content:
                    turn_ids.extend([self.think_start_id, *self.encode(f"\n{thinking}\n"), self.think_end_id, *nl_ids])
                if content:
                    turn_ids.extend(self.encode(content))
                turn_ids.append(self.im_end_id)
                input_ids.extend(turn_ids)
                labels.extend([-100] * len(turn_ids) if msg.get("loss") is False else turn_ids)
                input_ids.extend(nl_ids)
                labels.extend([-100] * len(nl_ids))
            else:
                turn_ids = [*(self.encode(content) if content else ()), self.im_end_id, *nl_ids]
                input_ids.extend(turn_ids)
                labels.extend([-100] * len(turn_ids))

        if add_generation_prompt:
            gen_ids = [self.im_start_id, *self.encode("assistant\n")]
            if enable_thinking:
                gen_ids.extend([self.think_start_id, *nl_ids])
            input_ids.extend(gen_ids)
            labels.extend([-100] * len(gen_ids))

        return input_ids, labels


class BPETokenizer(_BaseTokenizer):
    """Byte-level BPE tokenizer with strict ChatML special tokens."""

    def __init__(
        self,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        merges: Sequence[tuple[int, int]] = (),
    ) -> None:
        self._init_specials(special_tokens, offset=0)
        self._byte_offset = len(self.special_tokens_list)
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.merge_to_id: dict[tuple[int, int], int] = {}
        self.id_to_bytes: dict[int, bytes] = {self._byte_offset + b: bytes([b]) for b in range(256)}
        next_id = self._byte_offset + 256
        for a, b in self.merges:
            self.merge_to_id[(a, b)] = next_id
            self.id_to_bytes[next_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            next_id += 1
        self._vocab_size = next_id
        self._piece_cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def train(self, texts_iter: Iterable[str], vocab_size: int) -> BPETokenizer:
        base_vocab = self._byte_offset + 256
        if vocab_size < base_vocab:
            raise ValueError(f"vocab_size ({vocab_size}) must be >= {base_vocab}")

        offset = self._byte_offset
        word_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts_iter:
            if text:
                for piece in PRETOKENIZE_RE.findall(text):
                    word_counts[tuple(offset + b for b in piece.encode("utf-8"))] += 1

        words = [list(w) for w in word_counts]
        freqs = list(word_counts.values())
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            freq = freqs[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(wi)

        # Lazy max-heap: stale entries are skipped once pair_counts diverges.
        heap = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= 2]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []

        for merge_idx in range(vocab_size - base_vocab):
            best_pair = None
            while heap:
                neg_cnt, pair = heapq.heappop(heap)
                cur = pair_counts.get(pair, 0)
                if cur >= 2 and -neg_cnt == cur:
                    best_pair = pair
                    break
            if best_pair is None:
                break

            a, b = best_pair
            new_id = base_vocab + merge_idx
            merges.append(best_pair)
            dirty: set[tuple[int, int]] = set()
            for wi in pair_to_words.pop(best_pair, set()):
                w = words[wi]
                new_w = _merge_pair(w, a, b, new_id)
                if len(new_w) == len(w):
                    continue
                freq = freqs[wi]
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    pair_counts[p] -= freq
                    dirty.add(p)
                words[wi] = new_w
                for i in range(len(new_w) - 1):
                    p = (new_w[i], new_w[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(wi)
                    dirty.add(p)

            pair_counts[best_pair] = 0
            for p in dirty:
                if (c := pair_counts.get(p, 0)) >= 2:
                    heapq.heappush(heap, (-c, p))

        self.merges = merges
        self._rebuild_tables()
        return self

    @classmethod
    def train_from_hf(cls, cfg) -> BPETokenizer:
        from mini_llm.data import _load_hf_splits

        ds = _load_hf_splits(cfg.dataset_name, cfg.dataset_config, cfg.split, streaming=True)
        max_docs, text_field = getattr(cfg, "max_docs", None), getattr(cfg, "text_field", "text")

        def _iter_texts() -> Iterable[str]:
            count = 0
            for row in ds:
                if max_docs is not None and count >= max_docs:
                    break
                if (text := extract_row_text(row, text_field)):
                    yield text
                    count += 1

        tok = cls().train(_iter_texts(), vocab_size=cfg.vocab_size)
        if (save_path := getattr(cfg, "save_path", None)):
            tok.save(save_path)
        return tok

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        if (cached := self._piece_cache.get(piece)) is not None:
            return cached
        ids = [self._byte_offset + b for b in piece.encode("utf-8")]
        if len(ids) >= 2 and self.merge_ranks:
            ranks = self.merge_ranks
            # Greedily apply the earliest-learned (lowest-rank) merge until no pair matches.
            while len(ids) >= 2:
                best = min(
                    ((ranks[p], p) for i in range(len(ids) - 1) if (p := (ids[i], ids[i + 1])) in ranks),
                    default=None,
                )
                if best is None:
                    break
                a, b = best[1]
                ids = _merge_pair(ids, a, b, self.merge_to_id[best[1]])
        out = tuple(ids)
        if len(self._piece_cache) < 65536:
            self._piece_cache[piece] = out
        return out

    def _encode_chunk(self, chunk: str) -> list[int]:
        out: list[int] = []
        for piece in PRETOKENIZE_RE.findall(chunk):
            out.extend(self._encode_piece(piece))
        return out

    def _decode_chunk(self, ids: list[int]) -> str:
        return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "special_tokens": self.special_tokens_list, "merges": [list(m) for m in self.merges]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            special_tokens=payload["special_tokens"],
            merges=[(int(a), int(b)) for a, b in payload["merges"]],
        )


class TiktokenTokenizer(_BaseTokenizer):
    """Tiktoken wrapper appending strict ChatML special tokens after the base vocabulary."""

    def __init__(self, encoding_name: str = "gpt2", special_tokens: Sequence[str] = SPECIAL_TOKENS) -> None:
        import tiktoken

        self.encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)
        self._base_vocab_size = int(self._enc.n_vocab)
        self._init_specials(special_tokens, offset=self._base_vocab_size)

    @property
    def vocab_size(self) -> int:
        return self._base_vocab_size + len(self.special_tokens_list)

    def _encode_chunk(self, chunk: str) -> list[int]:
        # Treat literal base specials (e.g. <|endoftext|>) as ordinary text rather than raising.
        return self._enc.encode(chunk, disallowed_special=())

    def _decode_chunk(self, ids: list[int]) -> str:
        return self._enc.decode(ids)


def load_tokenizer(path_or_name: str | Path) -> BPETokenizer | TiktokenTokenizer:
    spec = str(path_or_name)
    if spec.startswith("tiktoken:"):
        return TiktokenTokenizer(spec.split(":", 1)[1])
    return BPETokenizer.load(spec)

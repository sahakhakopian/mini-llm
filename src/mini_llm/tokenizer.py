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

    
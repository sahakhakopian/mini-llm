from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mini_llm.data import (
    AsyncPackedDataLoader,
    CachedDocumentDataset,
    _RoundRobinMix,
    _extract_dpo_triplet,
    _load_hf_splits,
    build_pretrain_dataloader,
    build_sft_dataloader,
    cache_documents,
    load_dpo_dataset,
    load_rlvr_dataset,
    normalize_sft_example,
)
from mini_llm.tokenizer import (
    BPETokenizer,
    SPECIAL_TOKENS,
    TiktokenTokenizer,
    extract_row_text,
    load_tokenizer,
)


@pytest.fixture(scope="module")
def trained_tokenizer() -> BPETokenizer:
    corpus = [
        "The quick brown fox jumps over the lazy dog. " * 20,
        "Transformer models use attention, RMSNorm, SwiGLU, and RoPE! " * 20,
        "def forward(self, x_input): return x_input * 2 + 1\n" * 15,
        "Hello world! Café naïve résumé 日本語 🚀✨\n\t  spaced   text." * 10,
    ]
    return BPETokenizer().train(corpus, vocab_size=360)


def test_bpe_train_save_load_and_extract_text(trained_tokenizer: BPETokenizer, tmp_path, monkeypatch):
    assert len(SPECIAL_TOKENS) + 256 < trained_tokenizer.vocab_size <= 360
    assert (trained_tokenizer.bos_id, trained_tokenizer.eos_id, trained_tokenizer.pad_id) == (0, 1, 2)

    save_path = tmp_path / "tokenizer.json"
    trained_tokenizer.save(save_path)
    reloaded = load_tokenizer(save_path)
    assert isinstance(reloaded, BPETokenizer)
    assert reloaded.vocab_size == trained_tokenizer.vocab_size
    assert reloaded.merges == trained_tokenizer.merges

    samples = [
        "The quick brown fox jumps over the lazy dog.",
        "def forward(self, x_input): return x_input * 2 + 1\n",
        "   leading and   trailing   \t\n\n  whitespace  ",
        "Unicode: Café naïve résumé — 日本語, Привет, 🚀🔥🧠!",
        "Specials: <|bos|>hello<think>step 1</think>world<|eos|>",
        "",
    ]
    for text in samples:
        ids = trained_tokenizer.encode(text)
        assert ids == reloaded.encode(text)
        assert reloaded.decode(ids, skip_special_tokens=False) == text

    bounded = reloaded.encode(samples[0], add_bos=True, add_eos=True)
    assert bounded[0] == reloaded.bos_id and bounded[-1] == reloaded.eos_id
    assert len(bounded) < len(samples[0].encode("utf-8")) + 2
    assert reloaded.decode(bounded, skip_special_tokens=True) == samples[0]

    # Generic text_field + standard fallbacks
    assert extract_row_text({"custom": "abc", "text": "def"}, "custom") == "abc"
    assert extract_row_text({"content": "print(1)"}, "text") == "print(1)"
    assert extract_row_text({"code": "def f(): pass"}, "text") == "def f(): pass"
    assert extract_row_text({"document": "hello doc"}, "text") == "hello doc"
    assert extract_row_text({"other": 123}, "text") is None

    # Mocked train_from_hf
    import datasets

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda name: ["default"])
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: [{"text": "hello world " * 20}] * 6)
    hf_tok = BPETokenizer.train_from_hf(
        SimpleNamespace(
            dataset_name="org/mock", dataset_config=None, split="train",
            text_field="text", max_docs=4, vocab_size=280, save_path=str(tmp_path / "hf_tok.json"),
        )
    )
    assert hf_tok.vocab_size <= 280 and (tmp_path / "hf_tok.json").exists()


def test_chat_template_thinking_tools_and_masking(trained_tokenizer: BPETokenizer):
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "thinking": "2 + 2 equals 4.", "content": "4"},
    ]
    ids, labels = trained_tokenizer.apply_chat_template(messages, add_generation_prompt=False, enable_thinking=True)
    assert len(ids) == len(labels) and ids[0] == trained_tokenizer.bos_id and labels[0] == -100
    assert trained_tokenizer.decode(ids, skip_special_tokens=False) == (
        "<|bos|><|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n2 + 2 equals 4.\n</think>\n4<|im_end|>\n"
    )

    first_sup = next(i for i, lbl in enumerate(labels) if lbl != -100)
    last_sup = max(i for i, lbl in enumerate(labels) if lbl != -100)
    assert all(lbl == -100 for lbl in labels[:first_sup])
    assert all(lbl == -100 for lbl in labels[last_sup + 1 :])
    assert labels[first_sup : last_sup + 1] == ids[first_sup : last_sup + 1]
    assert ids[first_sup] == trained_tokenizer.think_start_id
    assert ids[last_sup] == trained_tokenizer.im_end_id

    ids_no_think, _ = trained_tokenizer.apply_chat_template(messages, enable_thinking=False)
    assert trained_tokenizer.think_start_id not in ids_no_think
    assert trained_tokenizer.think_end_id not in ids_no_think

    gen_ids, gen_labels = trained_tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, enable_thinking=True)
    assert trained_tokenizer.decode(gen_ids, skip_special_tokens=False).endswith("<|im_start|>assistant\n<think>\n")
    assert all(lbl == -100 for lbl in gen_labels)

    with pytest.raises(ValueError, match="Unsupported chat role"):
        trained_tokenizer.apply_chat_template([{"role": "invalid", "content": "x"}])


@pytest.mark.parametrize("spec,expected_base", [("tiktoken:gpt2", 50257), ("tiktoken:cl100k_base", 100277)])
def test_tiktoken_tokenizer_roundtrip_and_chat_template(spec: str, expected_base: int):
    tok = load_tokenizer(spec)
    assert isinstance(tok, TiktokenTokenizer)
    assert tok.vocab_size == expected_base + len(SPECIAL_TOKENS)
    assert (tok.bos_id, tok.eos_id, tok.im_start_id, tok.im_end_id) == (
        expected_base, expected_base + 1, expected_base + 3, expected_base + 4
    )

    for text in (
        "The quick brown fox jumps over the lazy dog.",
        "Unicode: Café naïve résumé — 日本語, 🚀✨!",
        "Specials: <|bos|>hello<think>step 1</think>world<|eos|>",
        "Literal base special: <|endoftext|> stays safe.",
        "",
    ):
        assert tok.decode(tok.encode(text), skip_special_tokens=False) == text

    msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "thinking": "greet", "content": "Hello!"},
    ]
    ids, labels = tok.apply_chat_template(msgs, add_generation_prompt=False, enable_thinking=True)
    sup = [t for t, l in zip(ids, labels) if l != -100]
    assert sup[0] == tok.think_start_id and sup[-1] == tok.im_end_id



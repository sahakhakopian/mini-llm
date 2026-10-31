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


def test_cached_documents_and_packed_dataloader(trained_tokenizer: BPETokenizer, tmp_path):
    docs = [
        ([0, 10, 11, 12, 1], [0, 0, 1, 1, 1]),
        ([0, 20, 21, 1], [0, 1, 1, 1]),
        ([0, 30, 31, 32, 33, 34, 1], [0, 0, 0, 1, 1, 1, 1]),
    ]
    cache_dir = cache_documents(docs, tmp_path / "sft_cache", has_mask=True)
    assert (cache_dir / "tokens.bin").exists() and (cache_dir / "masks.bin").exists()
    assert np.load(cache_dir / "offsets.npy").tolist() == [0, 5, 9, 16]

    ds = CachedDocumentDataset(cache_dir)
    assert len(ds) == 3
    for i, (exp_toks, exp_mask) in enumerate(docs):
        toks, mask = ds[i]
        assert toks.tolist() == exp_toks and mask is not None and mask.tolist() == exp_mask

    # Pretrain packing invariants (zero cross-doc leakage, pos resets, prev_token_ids)
    raw_docs = [
        np.array([0, 10, 11, 12, 13, 1], dtype=np.int64),
        np.array([0, 20, 21, 22, 1], dtype=np.int64),
        np.array([0, 30, 31, 32, 33, 34, 35, 1], dtype=np.int64),
    ]
    with AsyncPackedDataLoader(raw_docs, max_tokens_per_batch=16, bos_id=0, num_prefetch=2, pin_memory=False) as loader:
        batch = next(iter(loader))

    assert batch["input_ids"].shape == (16,) and batch["cu_seqlens"].dtype == torch.int32
    cu = batch["cu_seqlens"].tolist()
    assert cu == [0, 6, 11, 16] and batch["max_seqlen"] == 6
    for s, e in zip(cu[:-1], cu[1:]):
        assert batch["position_ids"][s:e].tolist() == list(range(e - s))
        assert batch["labels"][e - 1].item() == -100
        assert batch["labels"][s : e - 1].tolist() == batch["input_ids"][s + 1 : e].tolist()
        assert batch["prev_token_ids"][s].item() == 0
        assert batch["prev_token_ids"][s + 1 : e].tolist() == batch["input_ids"][s : e - 1].tolist()

    # SFT assistant-only masking inside packed batch
    msgs = [{"role": "user", "content": "Say hi."}, {"role": "assistant", "thinking": "greet", "content": "Hi!"}]
    ids, tok_labels = trained_tokenizer.apply_chat_template(msgs, enable_thinking=True)
    doc = (np.array(ids, dtype=np.int64), np.array([1 if l != -100 else 0 for l in tok_labels], dtype=np.uint8))
    with AsyncPackedDataLoader([doc, doc], max_tokens_per_batch=len(ids) * 2, bos_id=trained_tokenizer.bos_id, pin_memory=False) as loader:
        sft_batch = next(iter(loader))

    first_sup = next(i for i, l in enumerate(tok_labels) if l != -100)
    for start in (0, len(ids)):
        assert all(sft_batch["labels"][start + k].item() == -100 for k in range(first_sup - 1))
        assert sft_batch["labels"][start + first_sup - 1].item() == trained_tokenizer.think_start_id
        assert sft_batch["labels"][start + len(ids) - 1].item() == -100


def test_streaming_and_cached_builders(trained_tokenizer: BPETokenizer, tmp_path, monkeypatch):
    fake_pre = [{"text": f"Doc {i}: the quick brown fox jumps over the lazy dog."} for i in range(12)]
    fake_sft = [
        {"messages": [{"role": "user", "content": f"Q {i}"}, {"role": "assistant", "thinking": "t", "content": f"A {i}"}]}
        for i in range(12)
    ]

    class _FakeStream(list):
        def shuffle(self, buffer_size=1000, seed=42):
            return self

    import datasets

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda name: ["default"])
    monkeypatch.setattr(
        datasets, "load_dataset",
        lambda name, config=None, split="train", streaming=True: _FakeStream(fake_pre if name == "fake/pre" else fake_sft),
    )

    for streaming in (True, False):
        pre_cfg = SimpleNamespace(
            dataset_name="fake/pre", dataset_config=None, split="train", text_field="text",
            streaming=streaming, shuffle_buffer_size=10, cache_dir=str(tmp_path / "cache"),
            max_docs=10, max_tokens_per_batch=32, max_seq_len=64, num_prefetch=2,
        )
        with build_pretrain_dataloader(pre_cfg, trained_tokenizer, infinite=False, pin_memory=False) as loader:
            b = next(iter(loader))
            assert b["input_ids"].shape == (32,) and b["cu_seqlens"][-1].item() == 32

        sft_cfg = SimpleNamespace(
            dataset_name="fake/sft", dataset_config=None, split="train", text_field="messages",
            streaming=streaming, shuffle_buffer_size=10, cache_dir=str(tmp_path / "cache"),
            max_docs=10, max_tokens_per_batch=40, max_seq_len=64, num_prefetch=2,
        )
        with build_sft_dataloader(sft_cfg, trained_tokenizer, enable_thinking=True, infinite=False, pin_memory=False) as loader:
            b = next(iter(loader))
            assert b["input_ids"].shape == (40,) and (b["labels"] == -100).any() and (b["labels"] != -100).any()


def test_generic_sft_dpo_rlvr_and_multi_config_loading(trained_tokenizer: BPETokenizer, tmp_path, monkeypatch):
    # SFT formats: messages with tools + reasoning_content + tool_calls + loss=False + content blocks
    agent_row = {
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "messages": [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": [{"type": "text", "text": "Read foo.py"}]},
            {
                "role": "assistant", "content": "", "reasoning_content": "Inspect foo.py.",
                "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'}}],
                "loss": False,
            },
            {"role": "tool", "content": "x = 1"},
            {"role": "assistant", "content": "foo.py sets x = 1.", "reasoning_content": "Done.", "loss": True},
        ],
    }
    msgs = normalize_sft_example(agent_row)
    assert msgs[0]["role"] == "system" and "<tools>" in msgs[0]["content"] and "read_file" in msgs[0]["content"]
    assert msgs[2]["thinking"] == "Inspect foo.py." and "<tool_call>" in msgs[2]["content"] and msgs[2]["loss"] is False
    assert msgs[3]["role"] == "tool" and "<tool_response>" in msgs[3]["content"]

    ids, labels = trained_tokenizer.apply_chat_template(msgs, enable_thinking=True)
    supervised = trained_tokenizer.decode([t for t, l in zip(ids, labels) if l != -100], skip_special_tokens=False)
    assert "foo.py sets x = 1." in supervised and "Inspect foo.py." not in supervised
    assert labels[ids.index(trained_tokenizer.tool_resp_start_id)] == -100

    # ShareGPT, Alpaca, Q&A SFT formats
    assert normalize_sft_example({"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hey"}]}) == [
        {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"},
    ]
    assert normalize_sft_example({"instruction": "Add", "input": "1+1", "output": "2"}) == [
        {"role": "user", "content": "Add\n\n1+1"}, {"role": "assistant", "content": "2"},
    ]
    assert normalize_sft_example({"question": "Capital of France?", "answer": "Paris"}) == [
        {"role": "user", "content": "Capital of France?"}, {"role": "assistant", "content": "Paris"},
    ]

    # DPO formats
    assert _extract_dpo_triplet({"question": "2+2?", "accepted": "4", "rejected": "5"}) == ("2+2?", "4", "5")
    dpo_rows = load_dpo_dataset(
        cfg=None, tokenizer=trained_tokenizer, max_length=128, max_prompt_length=64,
        examples=[
            {"chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
             "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bye."}]},
            {"chosen": "\n\nHuman: 2+2?\n\nAssistant: 4", "rejected": "\n\nHuman: 2+2?\n\nAssistant: 5"},
            {"prompt": "Capital of France?", "chosen": "Paris", "rejected": "Lyon"},
        ],
    )
    assert len(dpo_rows) == 3
    for row in dpo_rows:
        assert row["chosen_ids"][: row["prompt_len"]] == row["prompt_ids"]
        assert row["rejected_ids"][: row["prompt_len"]] == row["prompt_ids"]
        assert row["chosen_ids"] != row["rejected_ids"]

    # RLVR formats: math (#### & \boxed{}), code (assertions & stdin_stdout), local Harbor dir
    rlvr = load_rlvr_dataset(
        cfg=None,
        examples=[
            {"question": "What is 6*7?", "answer": "6*7 = 42.\n#### 42"},
            {"problem": "What is 1+1?", "solution": "Therefore \\boxed{2}."},
            {"prompt": "Write add(a,b)", "tests": ["assert add(1,2) == 3"]},
            {"prompt": "Echo", "verification_info": '{"inputs": ["3"], "outputs": ["3"]}'},
        ],
    )
    assert rlvr[0] == {"prompt": "What is 6*7?", "answer": "42", "task_type": "math"}
    assert rlvr[1] == {"prompt": "What is 1+1?", "answer": "2", "task_type": "math"}
    assert rlvr[2]["task_type"] == "code" and rlvr[2]["tests"] == ["assert add(1,2) == 3"]
    assert rlvr[3]["task_type"] == "code" and rlvr[3]["tests"] == [{"type": "stdin_stdout", "input": "3", "output": "3"}]

    task_dir = tmp_path / "harbor_task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Create answer.txt with 42.", encoding="utf-8")
    (task_dir / "task.toml").write_text('name = "sample"\n', encoding="utf-8")
    harbor_rows = load_rlvr_dataset(SimpleNamespace(data=SimpleNamespace(dataset_name=str(task_dir), max_docs=5), seed=42))
    assert len(harbor_rows) == 1 and harbor_rows[0]["task_type"] == "harbor" and "42" in harbor_rows[0]["prompt"]

    # Heterogeneous multi-config _load_hf_splits + _RoundRobinMix fallback
    mix = list(_RoundRobinMix([[{"a": 1}, {"a": 2}], [{"b": 10}]], seed=42))
    assert len(mix) == 3 and {"a": 1} in mix and {"b": 10} in mix

    import datasets

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda name: ["cfg_a", "cfg_b"])
    monkeypatch.setattr(datasets, "load_dataset", lambda name, config=None, split="train", streaming=True: [{"cfg": config}])
    monkeypatch.setattr(datasets, "interleave_datasets", lambda *a, **kw: (_ for _ in ()).throw(ValueError("schema mismatch")))
    loaded = list(_load_hf_splits("fake/heterogeneous", None, "train", streaming=True))
    assert {r["cfg"] for r in loaded} == {"cfg_a", "cfg_b"}

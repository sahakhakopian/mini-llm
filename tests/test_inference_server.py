from __future__ import annotations

import json
from typing import Any, Iterator

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from mini_llm import _build_parser
from mini_llm.config import ModelConfig, PretrainConfig, ServeConfig
from mini_llm.inference import (
    FP4Linear,
    FP8Linear,
    InferenceEngine,
    PagedKVCache,
    quantize_model_fp4,
    quantize_model_fp8,
)
from mini_llm.model import Transformer
from mini_llm.server import create_app
from mini_llm.tokenizer import BPETokenizer, load_tokenizer
from mini_llm.train_utils import save_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32


def _make_tiny_model(
    vocab_size: int = 320,
    dim: int = 128,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    ffn_dim: int = 256,
    sliding_window: int = 8,
    sliding_window_pattern: str = "SF",
    mtp_steps: int = 2,
    seed: int = 42,
) -> Transformer:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=vocab_size, dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
        ffn_dim=ffn_dim, max_seq_len=128, sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern, bigram_vocab_size=256, mtp_steps=mtp_steps,
    )
    model = Transformer(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.05)
    return model.to(device=DEVICE, dtype=DTYPE).eval()


def _make_tiny_tokenizer() -> BPETokenizer:
    return BPETokenizer().train(
        [
            "Hello world! The quick brown fox jumps over the lazy dog.",
            "Testing streaming inference and speculative decoding on GPU and CPU.",
        ]
        * 20,
        vocab_size=320,
    )


class _MockEngine:
    """Deterministic engine emitting 3-char chunks to test tag-splitting across boundaries."""

    def __init__(self, tokenizer: BPETokenizer, canned_text: str) -> None:
        self.tokenizer = tokenizer
        self.canned_text = canned_text
        self.precision = "bf16"
        self.use_speculative = False

    def stream_generate(self, prompt_ids: list[int], **kwargs: Any) -> Iterator[dict[str, Any]]:
        chunks = [self.canned_text[i : i + 3] for i in range(0, len(self.canned_text), 3)]
        for idx, ch in enumerate(chunks):
            yield {"token_id": idx, "text": ch, "finished": False}
        yield {
            "token_id": None, "text": "", "finished": True, "finish_reason": "stop",
            "prompt_tokens": len(prompt_ids), "completion_tokens": len(chunks),
            "tokens_per_second": 100.0, "acceptance_rate": None, "generated_ids": list(range(len(chunks))),
        }

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        parts, final = [], {}
        for ev in self.stream_generate(**kwargs):
            if ev["finished"]:
                final = ev
            else:
                parts.append(ev["text"])
        return {
            "token_ids": final.get("generated_ids", []), "text": "".join(parts),
            "finish_reason": final.get("finish_reason", "stop"),
            "prompt_tokens": final.get("prompt_tokens", 0), "completion_tokens": final.get("completion_tokens", 0),
            "tokens_per_second": 100.0, "acceptance_rate": None,
        }


@torch.inference_mode()
def test_paged_kv_cache_parity_hybrid_swa() -> None:
    model = _make_tiny_model(sliding_window=8, sliding_window_pattern="SF", n_layers=4)
    tokens = torch.randint(10, 300, (24,), device=DEVICE, dtype=torch.int64)
    ref_logits = model(tokens)

    kv = PagedKVCache(
        num_layers=model.cfg.n_layers, num_blocks=32, block_size=4, n_kv_heads=model.kv_heads,
        head_dim=model.head_dim, device=DEVICE, dtype=DTYPE, sliding_window=model.cfg.sliding_window,
        all_sliding=False, loom_d_k=model.cfg.loom_d_k if model.cfg.use_loom else 0,
    )
    init_free = kv.num_free_blocks

    prefill_len = 12
    slots = kv.allocate(seq_id=1, num_tokens=prefill_len)
    pre_logits = model(
        input_ids=tokens[:prefill_len], position_ids=torch.arange(prefill_len, device=DEVICE, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, prefill_len], device=DEVICE, dtype=torch.int32), max_seqlen=prefill_len,
        kv_cache=kv, slot_mapping=slots, is_decode=False,
    )
    torch.testing.assert_close(pre_logits, ref_logits[:prefill_len], atol=2e-2, rtol=2e-2)

    decoded = []
    for pos in range(prefill_len, len(tokens)):
        slot = kv.allocate(seq_id=1, num_tokens=1)
        bt, cl = kv.get_block_tables([1])
        step_logits = model(
            input_ids=tokens[pos : pos + 1], position_ids=torch.tensor([pos], device=DEVICE, dtype=torch.int64),
            prev_token_ids=tokens[pos - 1 : pos], kv_cache=kv, slot_mapping=slot,
            block_tables=bt, context_lens=cl, is_decode=True,
        )
        decoded.append(step_logits[0])
    torch.testing.assert_close(torch.stack(decoded, dim=0), ref_logits[prefill_len:], atol=3e-2, rtol=3e-2)

    kv.truncate(seq_id=1, new_len=10)
    assert kv.context_lens[1] == 10 and len(kv.block_tables[1]) == 3
    kv.free(seq_id=1)
    assert kv.num_free_blocks == init_free

    swa_kv = PagedKVCache(num_layers=2, num_blocks=16, block_size=4, n_kv_heads=2, head_dim=32, device=DEVICE, dtype=DTYPE, sliding_window=8, all_sliding=True)
    swa_kv.allocate(seq_id=7, num_tokens=20)
    assert swa_kv.evict_sliding_window(seq_id=7) == 3
    swa_kv.free(seq_id=7)
    assert swa_kv.num_free_blocks == 16


@torch.inference_mode()
@pytest.mark.parametrize("prec,layer_cls,min_comp,min_cos", [("fp4", FP4Linear, 3.5, 0.90), ("fp8", FP8Linear, 1.85, 0.99)])
def test_quantize_model_fp4_and_fp8(prec: str, layer_cls: type[nn.Module], min_comp: float, min_cos: float) -> None:
    model = _make_tiny_model(dim=128, ffn_dim=256, n_layers=2, mtp_steps=0)
    tokens = torch.randint(10, 300, (20,), device=DEVICE, dtype=torch.int64)
    ref_logits = model(tokens)

    pred = (lambda m: m.in_features % 64 == 0) if prec == "fp4" else (lambda m: min(m.in_features, m.out_features) >= 32)
    orig_bytes = sum(
        m.weight.numel() * m.weight.element_size()
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and m.bias is None and "lm_head" not in name and pred(m)
    )
    quantize_model_fp4(model, group_size=64) if prec == "fp4" else quantize_model_fp8(model)

    assert isinstance(model.tok_embed, nn.Embedding) and isinstance(model.lm_head, nn.Linear)
    assert isinstance(model.layers[0].attn.o_proj, layer_cls) and isinstance(model.layers[0].ffn.down_proj, layer_cls)

    q_bytes = sum(
        m.qweight.numel() * m.qweight.element_size() + m.scales.numel() * m.scales.element_size()
        for m in model.modules() if isinstance(m, layer_cls)
    )
    assert orig_bytes / q_bytes > min_comp

    q_logits = model(tokens)
    assert torch.isfinite(q_logits).all()
    assert torch.nn.functional.cosine_similarity(ref_logits.float().reshape(-1), q_logits.float().reshape(-1), dim=0).item() > min_cos


@torch.inference_mode()
def test_mtp_speculative_equivalence_and_from_config(tmp_path) -> None:
    tok = _make_tiny_tokenizer()
    m_base = _make_tiny_model(vocab_size=tok.vocab_size, mtp_steps=3, seed=126)
    m_spec = _make_tiny_model(vocab_size=tok.vocab_size, mtp_steps=3, seed=126)
    m_spec.load_state_dict(m_base.state_dict())

    prompt_ids = tok.encode("Hello world! The quick brown", add_bos=True)
    eng_base = InferenceEngine(m_base, tok, use_speculative=False, kv_cache_blocks=64, kv_block_size=4)
    eng_spec = InferenceEngine(m_spec, tok, use_speculative=True, kv_cache_blocks=64, kv_block_size=4)

    base_res = eng_base.generate(prompt_ids, max_new_tokens=20, temperature=0.0, stop_ids=set())
    spec_res = eng_spec.generate(prompt_ids, max_new_tokens=20, temperature=0.0, stop_ids=set())
    assert len(base_res["token_ids"]) == 20 and spec_res["token_ids"] == base_res["token_ids"]
    assert spec_res["acceptance_rate"] is not None and eng_spec.kv_cache.num_free_blocks == 64

    sampled = eng_spec.generate(prompt_ids, max_new_tokens=12, temperature=0.8, top_p=0.9, stop_ids=set())
    assert len(sampled["token_ids"]) == 12 and sampled["acceptance_rate"] is not None

    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, m_base, None, None, step=1, config=PretrainConfig(model=m_base.cfg))

    for prec, cls in (("bf16", nn.Linear), ("fp8", FP8Linear), ("fp4", FP4Linear)):
        cfg = ServeConfig(
            checkpoint_path=str(ckpt_dir / "latest"), tokenizer_path=str(tok_path),
            precision=prec, fp4_group_size=64, kv_cache_blocks=64, kv_block_size=8, use_speculative=True,
        )
        eng = InferenceEngine.from_config(cfg)
        assert eng.precision == prec and isinstance(eng.model.layers[0].attn.o_proj, cls)
        assert len(eng.generate(prompt_ids, max_new_tokens=6, temperature=0.0, stop_ids=set())["token_ids"]) == 6

    with pytest.raises(ValueError, match="Unsupported precision"):
        InferenceEngine(m_base, tok, precision="int8")  # type: ignore[arg-type]

    # Tiktoken GPT-2 checkpoint + FP8 speculative inference
    g_tok = load_tokenizer("tiktoken:gpt2")
    g_model = _make_tiny_model(vocab_size=g_tok.vocab_size, dim=64, n_layers=2, n_heads=2, n_kv_heads=2, ffn_dim=128, mtp_steps=2, seed=99)
    g_ckpt = tmp_path / "ckpt_gpt2"
    save_checkpoint(g_ckpt, g_model, None, None, step=1, config=PretrainConfig(model=g_model.cfg))
    g_eng = InferenceEngine.from_config(
        ServeConfig(checkpoint_path=str(g_ckpt / "latest"), tokenizer_path="tiktoken:gpt2", precision="fp8", kv_cache_blocks=64, kv_block_size=8)
    )
    out = g_eng.generate(g_eng.tokenizer.encode("Hello GPT-2!", add_bos=True), max_new_tokens=6, temperature=0.0, stop_ids=set())
    assert len(out["token_ids"]) == 6 and isinstance(out["text"], str)


def test_fastapi_endpoints_ui_and_cli() -> None:
    tok = _make_tiny_tokenizer()
    model = _make_tiny_model(vocab_size=tok.vocab_size, mtp_steps=2, seed=7)
    client = TestClient(create_app(InferenceEngine(model, tok, use_speculative=True, kv_cache_blocks=64, kv_block_size=8), model_name="test-tiny"))

    # Static Web UI & asset checks
    r_ui = client.get("/")
    assert r_ui.status_code == 200 and "What can I help with?" in r_ui.text
    assert "/static/styles.css" in r_ui.text and "/static/app.js" in r_ui.text
    assert "Connect Coding Agent" not in r_ui.text
    assert "--sidebar-bg: #ffffff;" in client.get("/static/styles.css").text
    js_text = client.get("/static/app.js").text
    assert "PROMPT_POOL" in js_text and "deleteChat" in js_text

    # Health, models, and removed /v1/agent-config
    assert client.get("/health").json() == {"status": "ok", "model": "test-tiny", "precision": "bf16", "speculative": True}
    assert client.get("/v1/models").json()["data"][0]["id"] == "test-tiny"
    assert client.get("/v1/agent-config").status_code == 404

    # /v1/completions (non-streaming & streaming)
    r_cmpl = client.post("/v1/completions", json={"model": "test-tiny", "prompt": "Hello world", "max_tokens": 6, "temperature": 0.0})
    assert r_cmpl.status_code == 200 and r_cmpl.json()["object"] == "text_completion"
    with client.stream("POST", "/v1/completions", json={"model": "test-tiny", "prompt": "Hello world", "max_tokens": 6, "temperature": 0.0, "stream": True}) as resp:
        lines = [l for l in resp.iter_lines() if l.startswith("data: ")]
        assert lines[-1] == "data: [DONE]" and json.loads(lines[-2][6:])["choices"][0]["finish_reason"] in ("stop", "length")

    # /v1/chat/completions (non-streaming & streaming with usage)
    r_chat = client.post("/v1/chat/completions", json={"model": "test-tiny", "messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": 6, "temperature": 0.0})
    assert r_chat.status_code == 200 and r_chat.json()["choices"][0]["message"]["role"] == "assistant"
    with client.stream("POST", "/v1/chat/completions", json={"model": "test-tiny", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}) as resp:
        lines = [l for l in resp.iter_lines() if l.startswith("data: ")]
        chunks = [json.loads(l[6:]) for l in lines[:-1]]
        assert lines[-1] == "data: [DONE]" and chunks[0]["choices"][0]["delta"].get("role") == "assistant" and "usage" in chunks[-1]

    # CLI subcommands: 7 stages present, 'connect' removed
    parser = _build_parser()
    help_text = parser.format_help()
    for cmd in ("train-tokenizer", "pretrain", "sft", "dpo", "grpo", "opd", "serve"):
        assert cmd in help_text
    assert "connect" not in help_text
    with pytest.raises(SystemExit):
        parser.parse_args(["connect"])


def test_openai_responses_and_anthropic_protocols() -> None:
    tok = _make_tiny_tokenizer()
    canned = (
        'Inspecting repository files.</think>\nLet me check main.py.\n'
        '<tool_call>{"name": "read_file", "arguments": {"path": "main.py"}}</tool_call>'
    )
    client = TestClient(create_app(_MockEngine(tok, canned), model_name="local-model"))  # type: ignore[arg-type]

    # 1. OpenAI Chat Completions with tools (non-streaming & streaming)
    oa_tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    r_oa = client.post("/v1/chat/completions", json={"model": "local-model", "messages": [{"role": "user", "content": "Open main.py"}], "tools": oa_tools, "enable_thinking": True})
    oa_msg = r_oa.json()["choices"][0]["message"]
    assert r_oa.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert oa_msg["reasoning_content"] == "Inspecting repository files." and oa_msg["content"] == "Let me check main.py."
    assert oa_msg["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(oa_msg["tool_calls"][0]["function"]["arguments"]) == {"path": "main.py"}

    with client.stream("POST", "/v1/chat/completions", json={"model": "local-model", "messages": [{"role": "user", "content": "Open main.py"}], "tools": oa_tools, "enable_thinking": True, "stream": True}) as resp:
        chunks = [json.loads(l[6:]) for l in resp.iter_lines() if l.startswith("data: ") and l != "data: [DONE]"]
        assert "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks) == "Inspecting repository files."
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks).strip() == "Let me check main.py."
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 2. Anthropic Messages API (count_tokens, non-streaming, streaming, tool_result)
    anth_tools = [{"name": "read_file", "description": "Read file", "input_schema": {"type": "object"}}]
    r_cnt = client.post("/v1/messages/count_tokens", json={"model": "local-model", "system": [{"type": "text", "text": "Be concise."}], "messages": [{"role": "user", "content": "Open main.py"}], "tools": anth_tools})
    assert r_cnt.status_code == 200 and r_cnt.json()["input_tokens"] > 0

    r_anth = client.post(
        "/v1/messages",
        json={
            "model": "local-model", "system": "Be concise.", "tools": anth_tools,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Open main.py"}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x = 1"}]},
            ],
            "thinking": {"type": "enabled", "budget_tokens": 512}, "max_tokens": 256,
        },
    )
    anth = r_anth.json()
    assert anth["type"] == "message" and anth["stop_reason"] == "tool_use"
    assert [b["type"] for b in anth["content"]] == ["thinking", "text", "tool_use"]
    assert anth["content"][2]["name"] == "read_file" and anth["content"][2]["input"] == {"path": "main.py"}

    with client.stream("POST", "/v1/messages", json={"model": "local-model", "messages": [{"role": "user", "content": "Open main.py"}], "tools": anth_tools, "thinking": {"type": "enabled"}, "max_tokens": 256, "stream": True}) as resp:
        events = [json.loads(l[6:]) for l in resp.iter_lines() if l.startswith("data: ")]
        assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
        assert any(e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use" for e in events)
        assert [e for e in events if e["type"] == "message_delta"][-1]["delta"]["stop_reason"] == "tool_use"

    # 3. OpenAI Responses API (non-streaming & streaming)
    resp_tools = [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}]
    r_resp = client.post(
        "/v1/responses",
        json={
            "model": "local-model", "instructions": "Be concise.", "tools": resp_tools,
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Open main.py"}]}],
            "reasoning": {"effort": "medium"}, "max_output_tokens": 256,
        },
    )
    rb = r_resp.json()
    assert rb["object"] == "response" and rb["status"] == "completed"
    assert [item["type"] for item in rb["output"]] == ["reasoning", "message", "function_call"]
    assert rb["output"][2]["name"] == "read_file" and json.loads(rb["output"][2]["arguments"]) == {"path": "main.py"}

    with client.stream("POST", "/v1/responses", json={"model": "local-model", "input": "Open main.py", "tools": resp_tools, "reasoning": {"effort": "medium"}, "stream": True}) as resp:
        events = [json.loads(l[6:]) for l in resp.iter_lines() if l.startswith("data: ")]
        assert events[0]["type"] == "response.created" and events[-1]["type"] == "response.completed"
        assert any(i["type"] == "function_call" and i["name"] == "read_file" for i in events[-1]["response"]["output"])

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mini_llm.config import (
    CheckpointConfig,
    DPOConfig,
    EnvConfig,
    GRPOConfig,
    LogConfig,
    ModelConfig,
    OPDConfig,
    OptimConfig,
    PretrainConfig,
    SFTConfig,
    TeacherDomainConfig,
)
from mini_llm.data import AsyncPackedDataLoader
from mini_llm.dpo import train_dpo
from mini_llm.envs import (
    AutoRLEnv,
    HarborEnv,
    NeMoGymEnv,
    OpenEnvClient,
    VerifiersEnv,
    build_env,
    parse_tool_calls,
    resolve_hf_space_url,
    verify_code_solution,
)
from mini_llm.grpo import compute_grpo_loss, compute_reward, generate_env_rollouts, pack_masked_completion_sequences, train_grpo
from mini_llm.model import Transformer
from mini_llm.opd import train_opd
from mini_llm.sft import load_base_model, train_sft
from mini_llm.tokenizer import BPETokenizer
from mini_llm.train_utils import save_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_tiny_base(tmp_path: Path) -> tuple[BPETokenizer, ModelConfig, Path, dict[str, torch.Tensor]]:
    corpus = [
        "What is 2 + 2? The answer is 4.",
        "What is 3 + 5? The answer is 8.",
        "Hello world! Tell me a short story about a friendly cat.",
    ] * 10
    tok = BPETokenizer().train(corpus, vocab_size=300)
    tok.save(tmp_path / "tokenizer.json")

    model_cfg = ModelConfig(
        vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_dim=128, max_seq_len=160, sliding_window=32, sliding_window_pattern="SF",
        bigram_vocab_size=128, mtp_steps=1, mtp_loss_weight=0.2, use_loom=False,
    )
    torch.manual_seed(0)
    model = Transformer(model_cfg).to(DEVICE)
    torch.nn.init.normal_(model.lm_head.weight, mean=0.0, std=0.05)

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_dir = tmp_path / "base_ckpt"
    save_checkpoint(base_dir, model, None, None, step=1, config=PretrainConfig(model=model_cfg))
    return tok, model_cfg, base_dir / "latest", init_sd


def _params_changed(ckpt_path: Path, init_sd: dict[str, torch.Tensor]) -> bool:
    loaded = torch.load(ckpt_path / "model.pt", map_location="cpu", weights_only=True)
    return any(not torch.allclose(loaded[k].float(), init_sd[k].float()) for k in init_sd)


def _create_harbor_task(root: Path, name: str = "write-answer-task") -> Path:
    task_dir = root / name
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "instruction.md").write_text("Read input.txt and write its uppercase value to answer.txt.", encoding="utf-8")
    (task_dir / "task.toml").write_text(f'version = "1.0"\n[metadata]\nname = "{name}"\n', encoding="utf-8")
    (task_dir / "environment" / "input.txt").write_text("hello-harbor\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\n"
        'if [ -f answer.txt ] && [ "$(tr -d \'\\r\\n\' < answer.txt)" = "HELLO-HARBOR" ]; then\n'
        '  echo "1.0" > /logs/verifier/reward.txt; exit 0\nelse\n'
        '  echo "0.0" > /logs/verifier/reward.txt; exit 1\nfi\n',
        encoding="utf-8",
    )
    return task_dir


def _fast_optim() -> OptimConfig:
    return OptimConfig(muon_lr=0.01, adamw_lr=1e-3, wsd_warmup_ratio=0.0, wsd_decay_ratio=0.0)


def _start_http_server(handler_cls) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _send_json(handler: BaseHTTPRequestHandler, code: int, payload: dict) -> None:
    raw = json.dumps(payload).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def test_sft_and_dpo_smoke(tmp_path: Path) -> None:
    tok, _, base_ckpt, init_sd = _make_tiny_base(tmp_path)

    # SFT 1-step smoke
    msgs = [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "thinking": "2+2=4", "content": "4"}]
    ids, labels = tok.apply_chat_template(msgs, add_generation_prompt=False, enable_thinking=True)
    mask = np.asarray([1 if l != -100 else 0 for l in labels], dtype=np.uint8)
    loader = AsyncPackedDataLoader(
        doc_source=lambda: iter([(np.asarray(ids, dtype=np.int64), mask)] * 8),
        max_tokens_per_batch=64, bos_id=tok.bos_id, max_seq_len=64, num_prefetch=2, pin_memory=False,
    )
    sft_dir = tmp_path / "sft_ckpt"
    sft_cfg = SFTConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(sft_dir), save_interval=1),
        max_steps=1, grad_accum_steps=1, use_fp8=False, enable_thinking=True,
    )
    try:
        res_sft = train_sft(sft_cfg, dataloader=loader, tokenizer=tok)
    finally:
        loader.close()
    assert res_sft["step"] == 1 and math.isfinite(res_sft["metrics"]["loss"])
    assert (sft_dir / "latest" / "model.pt").exists() and _params_changed(sft_dir / "latest", init_sd)

    # DPO 1-step smoke
    pairs = [
        {"prompt": "What is 2 + 2?", "chosen": "The answer is 4.", "rejected": "99"},
        {"prompt": "What is 3 + 5?", "chosen": "The answer is 8.", "rejected": "No"},
    ]
    dpo_dir = tmp_path / "dpo_ckpt"
    dpo_cfg = DPOConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(dpo_dir), save_interval=1),
        max_steps=1, grad_accum_steps=1, beta=0.1, label_smoothing=0.05,
        batch_size=2, max_length=96, max_prompt_length=48,
    )
    res_dpo = train_dpo(dpo_cfg, dataset=pairs, tokenizer=tok)
    assert res_dpo["step"] == 1 and math.isfinite(res_dpo["metrics"]["loss"])
    assert 0.0 <= res_dpo["metrics"]["reward_acc"] <= 1.0 and _params_changed(dpo_dir / "latest", init_sd)



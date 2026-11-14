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


def test_grpo_rewards_and_smoke(tmp_path: Path) -> None:
    # Verifiable math/format/code rewards
    assert compute_reward("<think>2+2=4</think> \\boxed{4}", "4", "math") == pytest.approx(1.0)
    assert compute_reward("The total is #### 42", "42", "math") == pytest.approx(0.8)
    assert compute_reward("<think>guess</think> 99", "42", "math") == pytest.approx(0.2)
    assert compute_reward("<think>ok</think> done", "42", "format") == pytest.approx(1.0)
    assert compute_reward("\\boxed{1,200.0}", "1200", "exact") == pytest.approx(1.0)

    good_code = "<think>add</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    assert verify_code_solution(good_code, ["assert add(2, 3) == 5"]) == 1.0
    assert verify_code_solution(good_code, [{"type": "function_call", "fn_name": "add", "input": [4, 6], "output": 10}]) == 1.0
    stdin_code = "```python\nprint(int(input()) * 3)\n```"
    assert verify_code_solution(stdin_code, [{"type": "stdin_stdout", "input": "7\n", "output": "21"}]) == 1.0
    assert compute_reward(good_code, {"tests": ["assert add(2, 3) == 5"], "task_type": "code"}, "auto") == pytest.approx(1.0)

    # parse_tool_calls + assistant-only masking
    assert parse_tool_calls('<tool_call>{"name": "add", "arguments": {"a": 2, "b": 2}}</tool_call>')[0]["name"] == "add"

    packed = pack_masked_completion_sequences([([10, 11, 12, 13, 14, 15], [0, 0, 1, 0, 0, 1])], bos_id=0, device=torch.device("cpu"))
    assert packed["labels"].tolist() == [-100, 12, -100, -100, 15, -100]

    # DAPO clip-higher + GSPO sequence-level ratio verification
    old_lp = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
    # Seq 0 (3 tokens): mean log diff = log(1.25) -> ratio 1.25 (unclipped under clip_eps_high=0.28, clipped under 0.2)
    # Seq 1 (2 tokens): mean log diff = log(1.50) -> ratio 1.50 (clipped to 1.28)
    pi_lp = torch.tensor([math.log(1.25)] * 3 + [math.log(1.50)] * 2, requires_grad=True)
    sids = torch.tensor([0, 0, 0, 1, 1])
    valid = torch.ones(5, dtype=torch.bool)
    adv = torch.tensor([1.0, 1.0])
    loss_gspo, kl_gspo, cfrac = compute_grpo_loss(pi_lp, old_lp, None, adv, sids, valid, 2, 0.2, 0.28, 0.0, "gspo")
    assert kl_gspo == 0.0 and cfrac == pytest.approx(2.0 / 5.0)
    assert loss_gspo.item() == pytest.approx(-(3 * 1.25 + 2 * 1.28) / 5.0, rel=1e-4)
    loss_gspo.backward()
    assert pi_lp.grad is not None and torch.isfinite(pi_lp.grad).all()

    # Multi-iteration + mini-batch GSPO/DAPO GRPO smoke run (with kl_beta=0.0 and enable_thinking=True)
    tok, _, base_ckpt, init_sd = _make_tiny_base(tmp_path)
    out_dir = tmp_path / "grpo_none"
    cfg = GRPOConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        env=EnvConfig(backend="none", max_turns=2, timeout_s=2.0),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(out_dir), save_interval=1),
        max_steps=1, num_generations=2, num_iterations=2, mini_batch_size=1,
        max_new_tokens=16, batch_size=1, clip_eps_low=0.2, clip_eps_high=0.28,
        importance_sampling="gspo", kl_beta=0.0, reward_type="auto", enable_thinking=True,
    )
    res = train_grpo(cfg, dataset=[{"prompt": "What is 2 + 2?", "answer": "4"}], tokenizer=tok)
    assert res["step"] == 1 and math.isfinite(res["metrics"]["loss"]) and "clip_frac" in res["metrics"]
    assert (out_dir / "latest" / "model.pt").exists()
    assert _params_changed(out_dir / "latest", init_sd)


def test_openenv_harbor_nemo_gym_verifiers_and_auto_dispatch(tmp_path: Path, monkeypatch) -> None:
    tok, _, base_ckpt, _ = _make_tiny_base(tmp_path)

    # 1. OpenEnv local HTTP mock server + e2e GRPO + long-prompt alignment regression
    oe_counts = {"reset": 0, "step": 0, "state": 0}

    class _OpenEnvHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode() or "{}")
            if self.path == "/reset":
                oe_counts["reset"] += 1
                _send_json(self, 200, {"episode_id": f"ep_{oe_counts['reset']}", "observation": {"text": "Ready."}, "reward": 0.0, "done": False, "tools": [{"type": "function", "function": {"name": "echo"}}]})
            elif self.path == "/step":
                oe_counts["step"] += 1
                act = body.get("action", {})
                if act.get("type") == "call_tool" and act.get("name") == "echo":
                    msg = str(act.get("arguments", {}).get("msg", ""))
                    _send_json(self, 200, {"episode_id": body.get("episode_id"), "observation": {"text": f"echo:{msg}"}, "reward": 1.0 if msg == "42" else 0.1, "done": msg == "42"})
                else:
                    _send_json(self, 200, {"episode_id": body.get("episode_id"), "observation": {"text": "ok"}, "reward": 0.0, "done": True})
            else:
                _send_json(self, 404, {})

        def do_GET(self):
            if self.path.startswith("/state"):
                oe_counts["state"] += 1
                _send_json(self, 200, {"status": "ok"})
            else:
                _send_json(self, 404, {})

    oe_srv, oe_url = _start_http_server(_OpenEnvHandler)
    try:
        with OpenEnvClient(base_url=oe_url, timeout_s=5.0) as client:
            assert "Ready" in client.reset({"prompt": "Echo 42"}).observation and '"echo"' in client.system_prompt()
            s1 = client.step('<tool_call>{"name": "echo", "arguments": {"msg": "hi"}}</tool_call>')
            assert not s1.done and s1.reward == pytest.approx(0.1) and "echo:hi" in s1.observation
            s2 = client.step('<tool_call>{"name": "echo", "arguments": {"msg": "42"}}</tool_call>')
            assert s2.done and client.verify("", None) == pytest.approx(1.1) and client.state()["status"] == "ok"

        oe_cfg = GRPOConfig(
            init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
            env=EnvConfig(backend="auto", env_id=oe_url, max_turns=2, timeout_s=5.0),
            optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
            checkpoint=CheckpointConfig(dir=str(tmp_path / "grpo_oe"), save_interval=1),
            max_steps=1, num_generations=2, max_new_tokens=16, batch_size=1,
        )
        oe_cfg.data.dataset_name = ""
        res_oe = train_grpo(oe_cfg, dataset=None, tokenizer=tok)
        assert res_oe["step"] == 1 and math.isfinite(res_oe["metrics"]["loss"]) and oe_counts["step"] >= 2

        m_tiny, m_cfg = load_base_model(base_ckpt, DEVICE)
        with OpenEnvClient(base_url=oe_url, timeout_s=5.0) as oe_env:
            f_ids, masks, _, _, _ = generate_env_rollouts(
                m_tiny, tok, [[tok.bos_id] + [10] * (m_cfg.max_seq_len + 20)], oe_env, max_new_tokens=32, max_turns=2, device=DEVICE
            )
        assert len(f_ids[0]) <= m_cfg.max_seq_len and sum(masks[0]) >= 16
    finally:
        oe_srv.shutdown()
        oe_srv.server_close()

    # 2. HarborEnv direct check + auto-task GRPO
    task_dir = _create_harbor_task(tmp_path / "harbor_tasks")
    with HarborEnv(env_id=str(task_dir), timeout_s=5.0, use_docker=False) as h_env:
        tasks = h_env.load_tasks()
        assert len(tasks) == 1 and tasks[0]["task_type"] == "harbor"
        h_env.reset(tasks[0])
        assert "escapes workspace" in h_env.step('<tool_call>{"name": "write_file", "arguments": {"path": "../bad.txt", "content": "x"}}</tool_call>').observation
        assert h_env.verify("", tasks[0]) == pytest.approx(0.0)
        assert "hello-harbor" in h_env.step('<tool_call>{"name": "bash", "arguments": {"command": "cat input.txt"}}</tool_call>').observation
        h_env.step('<tool_call>{"name": "write_file", "arguments": {"path": "answer.txt", "content": "HELLO-HARBOR\\n"}}</tool_call>')
        assert h_env.verify("", tasks[0]) == pytest.approx(1.0)

    h_cfg = GRPOConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        env=EnvConfig(backend="harbor", env_id=str(task_dir), max_turns=2, timeout_s=5.0),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(tmp_path / "grpo_harbor"), save_interval=1),
        max_steps=1, num_generations=2, max_new_tokens=16, batch_size=1,
    )
    assert math.isfinite(train_grpo(h_cfg, dataset=None, tokenizer=tok)["metrics"]["loss"])

    # 3. NeMoGymEnv local HTTP mock server + e2e GRPO
    ng_counts = {"seed": 0, "lookup": 0, "fallback": 0, "verify": 0}

    class _NeMoHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode() or "{}")
            if self.path == "/seed_session":
                ng_counts["seed"] += 1
                _send_json(self, 200, {"resources_session_id": "s1", "observation": "Seeded.", "tools": [{"type": "function", "function": {"name": "lookup"}}]})
            elif self.path == "/lookup":
                ng_counts["lookup"] += 1
                _send_json(self, 200, {"observation": f"val={body.get('key')}:99", "done": False})
            elif self.path == "/step":
                ng_counts["fallback"] += 1
                _send_json(self, 200, {"observation": f"fb:{body.get('tool_name')}", "done": False})
            elif self.path == "/verify":
                ng_counts["verify"] += 1
                out_t = str(body.get("response", {}).get("output_text", ""))
                gold = str(body.get("ground_truth", ""))
                _send_json(self, 200, {"reward": 1.0 if (gold and gold in out_t) else 0.0})
            else:
                _send_json(self, 404, {})

    ng_srv, ng_url = _start_http_server(_NeMoHandler)
    try:
        with NeMoGymEnv(base_url=ng_url, tools=("lookup",), timeout_s=5.0) as ng:
            ex = {"prompt": "Find alpha.", "answer": "99", "task_id": "t1"}
            assert "Seeded" in ng.reset(ex).observation
            assert "val=alpha:99" in ng.step('<tool_call>{"name": "lookup", "arguments": {"key": "alpha"}}</tool_call>').observation
            assert "fb:other" in ng.step('<tool_call>{"name": "other", "arguments": {"x": 1}}</tool_call>').observation
            assert ng.verify("99", ex) == pytest.approx(1.0) and ng.verify("0", ex) == pytest.approx(0.0)

        ng_cfg = GRPOConfig(
            init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
            env=EnvConfig(backend="nemo_gym", base_url=ng_url, tools=["lookup"], max_turns=2, timeout_s=5.0),
            optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
            checkpoint=CheckpointConfig(dir=str(tmp_path / "grpo_ng"), save_interval=1),
            max_steps=1, num_generations=2, max_new_tokens=16, batch_size=1,
        )
        assert math.isfinite(train_grpo(ng_cfg, dataset=[{"prompt": "Find alpha.", "answer": "99"}], tokenizer=tok)["metrics"]["loss"])
        assert ng_counts["lookup"] == 1 and ng_counts["fallback"] == 1 and ng_counts["verify"] >= 4
    finally:
        ng_srv.shutdown()
        ng_srv.server_close()

    # 4. VerifiersEnv (local Python module with async env_response + Rubric) + e2e GRPO
    vf_mod_path = tmp_path / "demo_vf_env.py"
    vf_mod_path.write_text(
        "import json\n"
        "class _Rubric:\n"
        "    async def score_rollout(self, prompt, completion, answer, state, info):\n"
        "        text = ' '.join(str(m.get('content', '')) for m in completion)\n"
        "        return 1.0 if (answer and answer in text) else 0.0\n"
        "class _DemoVF:\n"
        "    system_prompt = 'Use tools when needed.'\n"
        "    oai_tools = [{'type': 'function', 'function': {'name': 'double'}}]\n"
        "    rubric = _Rubric()\n"
        "    def get_dataset(self, n=None):\n"
        "        rows = [{'prompt': 'Double 21.', 'answer': '42', 'id': 'v1'}]\n"
        "        return rows[:n] if n is not None else rows\n"
        "    async def env_response(self, messages, state):\n"
        "        last = messages[-1]\n"
        "        tcs = last.get('tool_calls') or []\n"
        "        if not tcs:\n"
        "            return [], state\n"
        "        args = json.loads(tcs[0]['function']['arguments'])\n"
        "        return [{'role': 'tool', 'content': str(int(args.get('x', 0)) * 2)}], state\n"
        "    def is_completed(self, messages, state):\n"
        "        return bool(messages) and messages[-1].get('role') == 'assistant' and not messages[-1].get('tool_calls')\n"
        "def load_environment(**kwargs):\n"
        "    return _DemoVF()\n",
        encoding="utf-8",
    )
    with VerifiersEnv(env_id=str(vf_mod_path), timeout_s=5.0) as vf:
        assert '"double"' in vf.system_prompt()
        tasks = vf.load_tasks()
        assert len(tasks) == 1 and tasks[0]["task_type"] == "verifiers"
        vf.reset(tasks[0])
        s1 = vf.step('<tool_call>{"name": "double", "arguments": {"x": 21}}</tool_call>')
        assert not s1.done and "42" in s1.observation and "<tool_response>" in s1.observation
        s2 = vf.step("The answer is 42.")
        assert s2.done and vf.verify("The answer is 42.", tasks[0]) == pytest.approx(1.0)

    vf_cfg = GRPOConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        env=EnvConfig(backend="verifiers", env_id=str(vf_mod_path), max_turns=2, timeout_s=5.0),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(tmp_path / "grpo_vf"), save_interval=1),
        max_steps=1, num_generations=2, max_new_tokens=16, batch_size=1,
    )
    assert math.isfinite(train_grpo(vf_cfg, dataset=None, tokenizer=tok)["metrics"]["loss"])

    # 5. AutoRLEnv / build_env / resolve_hf_space_url (all 4 backends, 100% mocked)
    assert resolve_hf_space_url("openenv/coding_env") == "https://openenv-coding-env.hf.space"
    with pytest.raises(ValueError):
        resolve_hf_space_url("invalid_no_slash")
    assert build_env(None) is None and build_env(EnvConfig(backend="none")) is None
    assert isinstance(AutoRLEnv(EnvConfig(backend="auto", env_id=str(vf_mod_path))), VerifiersEnv)
    assert isinstance(AutoRLEnv(EnvConfig(backend="auto", env_id=str(task_dir))), HarborEnv)

    import huggingface_hub

    class _FakeHfApi:
        def __init__(self, token=None): pass
        def space_info(self, repo_id):
            if repo_id == "openenv/demo":
                return SimpleNamespace(host="https://openenv-demo.hf.space")
            raise RuntimeError("not space")
        def dataset_info(self, repo_id, files_metadata=False):
            if repo_id == "org/nemo-gym-demo":
                return SimpleNamespace(tags=["nemo-gym"], siblings=[])
            if repo_id == "org/verifiers-demo":
                return SimpleNamespace(tags=["verifiers"], siblings=[])
            return SimpleNamespace(tags=["harbor"], siblings=[SimpleNamespace(rfilename="t1/instruction.md")])

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, repo_type="dataset": str(task_dir))

    with build_env(EnvConfig(backend="auto", env_id="openenv/demo")) as sp:
        assert isinstance(sp, OpenEnvClient) and sp.base_url == "https://openenv-demo.hf.space"
    with build_env(EnvConfig(backend="auto", env_id="org/nemo-gym-demo", base_url="http://127.0.0.1:11000")) as ng_h:
        assert isinstance(ng_h, NeMoGymEnv)
    assert isinstance(build_env(EnvConfig(backend="auto", env_id="org/harbor-demo")), HarborEnv)
    assert isinstance(build_env(EnvConfig(backend="auto", env_id="org/verifiers-demo")), VerifiersEnv)
    with pytest.raises(ValueError):
        build_env(EnvConfig(backend="local"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_env(EnvConfig(backend="unknown"))  # type: ignore[arg-type]


def test_mopd_multi_teacher_programmatic_and_config_driven(tmp_path: Path) -> None:
    tok, model_cfg, base_ckpt, init_sd = _make_tiny_base(tmp_path)
    task_dir = _create_harbor_task(tmp_path / "mopd_harbor")

    specialists: dict[str, Path] = {}
    for name, delta in (("math", 0.02), ("code", -0.02), ("agent", 0.03)):
        tm = Transformer(model_cfg).to(DEVICE)
        with torch.no_grad():
            for p in tm.parameters():
                p.add_(delta)
        tdir = tmp_path / f"teacher_{name}"
        save_checkpoint(tdir, tm, None, None, step=1, config=PretrainConfig(model=model_cfg))
        specialists[name] = tdir / "latest"

    # 1. Programmatic domain_teachers across VerifiersEnv + single-turn + HarborEnv
    vf_stub = SimpleNamespace(
        system_prompt="",
        get_dataset=lambda: [{"prompt": "What is 3 + 5?", "answer": "8"}],
        rubric=SimpleNamespace(reward_funcs=[lambda completion, answer: 1.0 if answer in str(completion) else 0.0]),
    )
    out_dir = tmp_path / "mopd_ckpt"
    cfg = OPDConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(out_dir), save_interval=1),
        max_steps=1, max_new_tokens=16, batch_size=3, kl_coef=1.0, enable_thinking=True, offload_teachers_to_cpu=True,
    )
    res = train_opd(
        cfg, tokenizer=tok,
        domain_teachers=[
            {"domain": "math", "model": str(specialists["math"]), "env": EnvConfig(backend="verifiers", extra={"env": vf_stub}, max_turns=2)},
            {"domain": "code", "model": str(specialists["code"]), "prompts": ["Write add(a, b)."], "env": None},
            {"domain": "agent", "model": str(specialists["agent"]), "env": EnvConfig(backend="harbor", env_id=str(task_dir), max_turns=2)},
        ],
    )
    assert res["step"] == 1 and math.isfinite(res["metrics"]["loss"]) and math.isfinite(res["metrics"]["rev_kl"])
    assert any(k.startswith("rev_kl_") for k in res["metrics"]) and _params_changed(out_dir / "latest", init_sd)

    # 2. Config-driven OPDConfig.teachers
    out_dir2 = tmp_path / "mopd_cfg_ckpt"
    cfg2 = OPDConfig(
        init_from=str(base_ckpt), tokenizer_path=str(tmp_path / "tokenizer.json"),
        teachers=[
            TeacherDomainConfig(domain="harbor_a", model=str(specialists["agent"]), dataset_name="", max_docs=2, env=EnvConfig(backend="harbor", env_id=str(task_dir), max_turns=2)),
            TeacherDomainConfig(domain="harbor_b", model=str(specialists["math"]), dataset_name=str(task_dir), max_docs=2, env=EnvConfig(backend="none")),
        ],
        optim=_fast_optim(), log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(out_dir2), save_interval=1),
        max_steps=1, max_new_tokens=16, batch_size=2, kl_coef=1.0,
    )
    res2 = train_opd(cfg2, tokenizer=tok)
    assert res2["step"] == 1 and math.isfinite(res2["metrics"]["loss"]) and (out_dir2 / "latest" / "model.pt").exists()

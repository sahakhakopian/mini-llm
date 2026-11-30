from __future__ import annotations

from contextlib import nullcontext
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mini_llm.config import (
    CheckpointConfig,
    DPOConfig,
    DataConfig,
    EnvConfig,
    GRPOConfig,
    LogConfig,
    ModelConfig,
    OPDConfig,
    OptimConfig,
    ParallelConfig,
    PretrainConfig,
    SFTConfig,
    ServeConfig,
    TokenizerConfig,
    from_dict,
    load_config,
    to_dict,
)
from mini_llm.data import AsyncPackedDataLoader, pack_documents
from mini_llm.model import MoELayer, Transformer
from mini_llm.optim import WSDScheduler, _apply_normuon_variance_reduction, build_optimizer, polar_express
from mini_llm.parallel import (
    apply_context_parallel,
    apply_expert_parallel,
    build_parallel_state,
    shard_batch_for_cp,
    slice_layers_for_pp,
)
from mini_llm.pretrain import StaticCUDAGraphRunner, estimate_flops_per_token, train_pretrain
from mini_llm.tokenizer import BPETokenizer
from mini_llm.train_utils import load_checkpoint, maybe_enable_fp8, save_checkpoint, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
AMP_CTX = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if USE_CUDA else nullcontext


def _tiny_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=256, dim=128, n_layers=4, n_heads=4, n_kv_heads=2, ffn_dim=256,
        max_seq_len=128, rope_theta=10000.0, norm_eps=1e-6, sliding_window=8,
        sliding_window_pattern="SSSF", attn_logit_softcap=50.0, final_logit_softcap=30.0,
        bigram_vocab_size=256, mtp_steps=2, mtp_loss_weight=0.2, mup_base_dim=64,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _randomize_zero_init(model: Transformer, std: float = 0.05) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("o_proj", "down_proj", "lm_head", "bigram_embed", ".proj.")):
                p.normal_(0.0, std)


class _SimplePagedKV:
    def __init__(self, n_layers: int, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int, dtype):
        self.block_size = block_size
        shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k_cache = [torch.zeros(shape, device=DEVICE, dtype=dtype) for _ in range(n_layers)]
        self.v_cache = [torch.zeros(shape, device=DEVICE, dtype=dtype) for _ in range(n_layers)]

    def write(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        s = slot_mapping.to(torch.int64)
        self.k_cache[layer_idx][s // self.block_size, s % self.block_size] = k.to(self.k_cache[layer_idx].dtype)
        self.v_cache[layer_idx][s // self.block_size, s % self.block_size] = v.to(self.v_cache[layer_idx].dtype)

    def get_layer_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[layer_idx], self.v_cache[layer_idx]


def test_zero_init_no_biases_and_softcapping():
    set_seed(0)
    cfg = _tiny_cfg()
    model = Transformer(cfg).to(DEVICE)

    loom_biased = ("w_sg", "w_r2", "w_rg", "w_w2", "w_wg")
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and not any(tok in name for tok in loom_biased):
            assert mod.bias is None, f"Unexpected bias in {name}"

    assert torch.all(model.lm_head.weight == 0) and torch.all(model.bigram_embed.weight == 0)
    assert [layer.attn.fa_window_size for layer in model.layers] == [(7, 0), (7, 0), (7, 0), (-1, -1)]

    batch = pack_documents([(np.arange(1, 17, dtype=np.int64), None)], bos_id=0)
    with AMP_CTX():
        out = model(
            batch["input_ids"].to(DEVICE), batch["position_ids"].to(DEVICE),
            cu_seqlens=batch["cu_seqlens"].to(DEVICE), max_seqlen=batch["max_seqlen"],
            prev_token_ids=batch["prev_token_ids"].to(DEVICE), labels=batch["labels"].to(DEVICE),
        )
    expected_ce = math.log(cfg.vocab_size)
    assert abs(out["lm_loss"].item() - expected_ce) < 1e-3
    assert abs(out["mtp_loss"].item() - expected_ce) < 1e-3

    # Final logit softcapping
    cap_model = Transformer(_tiny_cfg(final_logit_softcap=5.0, n_layers=2)).to(DEVICE)
    _randomize_zero_init(cap_model, std=2.0)
    with torch.no_grad(), AMP_CTX():
        logits = cap_model(torch.randint(1, cfg.vocab_size, (16,), device=DEVICE))
    assert logits.abs().max().item() <= 5.0 + 1e-3


def test_packed_varlen_doc_isolation_and_mtp():
    set_seed(123)
    cfg = _tiny_cfg(sliding_window=6, n_layers=2, mtp_steps=2)
    model = Transformer(cfg).to(DEVICE)
    _randomize_zero_init(model, std=0.08)

    d1a = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int64)
    d1b = np.array([11, 22, 33, 44, 55, 66, 77, 88, 99, 111], dtype=np.int64)
    d2 = np.array([5, 15, 25, 35, 45, 55, 65, 75], dtype=np.int64)
    ba, bb = pack_documents([(d1a, None), (d2, None)], bos_id=0), pack_documents([(d1b, None), (d2, None)], bos_id=0)
    s2 = len(d1a)

    with torch.no_grad(), AMP_CTX():
        la = model(ba["input_ids"].to(DEVICE), ba["position_ids"].to(DEVICE), cu_seqlens=ba["cu_seqlens"].to(DEVICE), max_seqlen=ba["max_seqlen"])
        lb = model(bb["input_ids"].to(DEVICE), bb["position_ids"].to(DEVICE), cu_seqlens=bb["cu_seqlens"].to(DEVICE), max_seqlen=bb["max_seqlen"])
    torch.testing.assert_close(la[s2:], lb[s2:], rtol=0.0, atol=0.0)

    def _run_bwd(b):
        lbl = b["labels"].clone().to(DEVICE)
        lbl[:s2] = -100
        model.zero_grad(set_to_none=True)
        with AMP_CTX():
            out = model(
                b["input_ids"].to(DEVICE), b["position_ids"].to(DEVICE),
                cu_seqlens=b["cu_seqlens"].to(DEVICE), max_seqlen=b["max_seqlen"],
                prev_token_ids=b["prev_token_ids"].to(DEVICE), labels=lbl,
            )
        out["loss"].backward()
        return out, {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    out_a, ga = _run_bwd(ba)
    out_b, gb = _run_bwd(bb)
    assert abs(out_a["lm_loss"].item() - out_b["lm_loss"].item()) < 1e-5
    assert abs(out_a["mtp_loss"].item() - out_b["mtp_loss"].item()) < 1e-5
    for name in ga:
        torch.testing.assert_close(ga[name], gb[name], rtol=1e-4, atol=1e-4)


def test_paged_kv_prefill_decode_verify_and_mtp_draft():
    set_seed(7)
    cfg = _tiny_cfg(sliding_window=6, sliding_window_pattern="SSSF", mtp_steps=2, use_loom=False)
    model = Transformer(cfg).to(DEVICE).eval()
    _randomize_zero_init(model, std=0.05)

    seq = torch.tensor([1, 12, 23, 34, 45, 56, 67, 78, 89, 91, 102, 113], device=DEVICE, dtype=torch.int64)
    pos = torch.arange(len(seq), device=DEVICE, dtype=torch.int64)
    prev = torch.cat([torch.zeros(1, device=DEVICE, dtype=torch.int64), seq[:-1]])
    dtype = torch.bfloat16 if USE_CUDA else torch.float32

    with torch.no_grad(), AMP_CTX():
        ref_logits, _ = model(seq, pos, prev_token_ids=prev, return_hidden=True)

    bs = 4
    kv = _SimplePagedKV(cfg.n_layers, 8, bs, cfg.n_kv_heads, cfg.dim // cfg.n_heads, dtype)
    bt = torch.tensor([[3, 1, 5, 2]], device=DEVICE, dtype=torch.int32)
    slots_for = lambda a, b: torch.tensor([int(bt[0, t // bs].item()) * bs + (t % bs) for t in range(a, b)], device=DEVICE, dtype=torch.int64)

    with torch.no_grad(), AMP_CTX():
        pre_l, _ = model(seq[:8], pos[:8], cu_seqlens=torch.tensor([0, 8], device=DEVICE, dtype=torch.int32), max_seqlen=8, prev_token_ids=prev[:8], kv_cache=kv, slot_mapping=slots_for(0, 8), is_decode=False, return_hidden=True)
        torch.testing.assert_close(pre_l, ref_logits[:8], rtol=1e-2, atol=2e-2)

        dec_l, dec_h = model(seq[8:9], pos[8:9], prev_token_ids=prev[8:9], kv_cache=kv, slot_mapping=slots_for(8, 9), block_tables=bt, context_lens=torch.tensor([9], device=DEVICE, dtype=torch.int32), is_decode=True, return_hidden=True)
        torch.testing.assert_close(dec_l[0], ref_logits[8], rtol=2e-2, atol=3e-2)

        ver_l = model(seq[9:12], pos[9:12], cu_seqlens=torch.tensor([0, 3], device=DEVICE, dtype=torch.int32), max_seqlen=3, prev_token_ids=prev[9:12], kv_cache=kv, slot_mapping=slots_for(9, 12), block_tables=bt, context_lens=torch.tensor([12], device=DEVICE, dtype=torch.int32), is_decode=False)
        torch.testing.assert_close(ver_l, ref_logits[9:12], rtol=1e-2, atol=2e-2)

        d_toks, d_logits = model.forward_mtp_draft(dec_h, seq[9:10], pos[8:9])
        assert d_toks.shape == (1, 2) and d_logits.shape == (1, 2, cfg.vocab_size) and torch.isfinite(d_logits).all()


def test_normuon_adamw_wsd_and_checkpoint_roundtrip(tmp_path: Path):
    set_seed(42)
    # Polar Express orthogonalization + NorMuon variance reduction
    G = torch.randn(4, 32, 64, device=DEVICE)
    Q = polar_express(G, steps=5).float()
    eye = torch.eye(32, device=DEVICE).unsqueeze(0).expand(4, -1, -1)
    assert ((Q @ Q.mT) - eye).abs().mean().item() < 0.15

    sbuf = torch.zeros(4, 1, 64, device=DEVICE)
    norm_before = Q.norm(dim=(-2, -1))
    Q_vr = _apply_normuon_variance_reduction(Q.clone(), sbuf, beta2=0.95)
    torch.testing.assert_close(Q_vr.norm(dim=(-2, -1)), norm_before, rtol=1e-3, atol=1e-3)

    # Parameter routing + convergence + WSD schedule (1-sqrt & cosine)
    cfg = _tiny_cfg(vocab_size=128, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, mtp_steps=1, use_loom=False)
    model = Transformer(cfg).to(DEVICE)
    optim_cfg = OptimConfig(muon_lr=0.03, adamw_lr=5e-3, weight_decay=0.01, wsd_warmup_ratio=0.1, wsd_decay_ratio=0.2)
    opt = build_optimizer(model, optim_cfg)

    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert id(model.tok_embed.weight) not in muon_ids and id(model.lm_head.weight) not in muon_ids
    assert id(model.layers[0].attn.o_proj.weight) in muon_ids

    sched = WSDScheduler.from_config(opt, optim_cfg, total_steps=20)
    cos_sched = WSDScheduler(opt, total_steps=20, warmup_steps=2, decay_steps=4, decay_style="cosine")
    assert cos_sched.get_lr_multiplier(0) < 1.0 and cos_sched.get_lr_multiplier(10) == 1.0 and cos_sched.get_lr_multiplier(20) == pytest.approx(0.1)

    docs = [
        (np.array([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 2], dtype=np.int64), None),
        (np.array([1, 7, 14, 21, 28, 35, 42, 49, 56, 63, 2], dtype=np.int64), None),
    ]
    batch = pack_documents(docs, bos_id=1)
    losses = []
    for step in range(1, 21):
        opt.zero_grad(set_to_none=True)
        with AMP_CTX():
            out = model(
                batch["input_ids"].to(DEVICE), batch["position_ids"].to(DEVICE),
                cu_seqlens=batch["cu_seqlens"].to(DEVICE), max_seqlen=int(batch["max_seqlen"]),
                prev_token_ids=batch["prev_token_ids"].to(DEVICE), labels=batch["labels"].to(DEVICE), bos_id=1,
            )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step(step)
        losses.append(out["loss"].item())
    assert losses[-1] < losses[0] * 0.4

    # Checkpoint exact save/load match
    ckpt_dir = save_checkpoint(tmp_path / "ckpt", model, opt, sched, step=20, config=cfg)
    model2 = Transformer(cfg).to(DEVICE)
    opt2 = build_optimizer(model2, optim_cfg)
    sched2 = WSDScheduler.from_config(opt2, optim_cfg, total_steps=20)
    info = load_checkpoint(ckpt_dir, model2, opt2, sched2)
    assert info["step"] == 20 and sched2.last_step == sched.last_step and sched2.get_last_lr() == sched.get_last_lr()
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0)


def test_moe_causality_flops_and_pretrain_smoke(tmp_path: Path):
    set_seed(11)
    cfg = _tiny_cfg(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=64, mtp_steps=1,
        use_moe=True, num_experts=4, num_experts_per_tok=2, num_shared_experts=1, moe_ffn_dim=64,
        moe_aux_loss_coef=0.01, moe_z_loss_coef=1e-3, moe_use_aux_free_balancing=True, moe_bias_update_rate=1e-2,
    )
    model = Transformer(cfg).to(DEVICE).train()
    assert isinstance(model.layers[0].ffn, MoELayer)
    bias_before = model.layers[0].ffn.expert_bias.clone()

    x = torch.randint(1, cfg.vocab_size, (24,), device=DEVICE)
    pos = torch.arange(24, device=DEVICE)
    cu = torch.tensor([0, 24], device=DEVICE, dtype=torch.int32)
    labels = torch.cat([x[1:], torch.tensor([-100], device=DEVICE)])

    with AMP_CTX():
        out = model(x, pos, cu_seqlens=cu, max_seqlen=24, labels=labels, bos_id=0)
    assert torch.isfinite(out["loss"]) and out["aux_loss"].item() > 0.0
    out["loss"].backward()
    assert model.layers[0].ffn.expert_bias.grad is None
    assert not torch.equal(model.layers[0].ffn.expert_bias, bias_before)

    # Bitwise causality with MoE + Loom + XSA
    model.eval()
    _randomize_zero_init(model, std=0.05)
    x2 = x.clone()
    x2[12:] = torch.randint(1, cfg.vocab_size, (12,), device=DEVICE)
    with torch.no_grad(), AMP_CTX():
        y1 = model(x, pos, cu_seqlens=cu, max_seqlen=24, bos_id=0)
        y2 = model(x2, pos, cu_seqlens=cu, max_seqlen=24, bos_id=0)
    assert (y1[:12] - y2[:12]).abs().max().item() == 0.0
    assert estimate_flops_per_token(model, 64) > 0.0

    # maybe_enable_fp8 gracefully handles CPU/CUDA
    fp8_m = maybe_enable_fp8(Transformer(_tiny_cfg(dim=64, n_layers=2, ffn_dim=128, mtp_steps=1)).to(DEVICE), use_fp8=True)
    with AMP_CTX():
        fp8_out = fp8_m(x, pos, cu_seqlens=cu, max_seqlen=24, labels=labels)
    fp8_out["loss"].backward()
    assert torch.isfinite(fp8_out["loss"])

    # 2-step Pretrain smoke run
    tok = BPETokenizer().train(["hello world! the quick brown fox jumps over the lazy dog. " * 20], vocab_size=300)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    raw_docs = [tok.encode("hello world! the quick brown fox jumps over the lazy dog.", add_bos=True, add_eos=True) for _ in range(16)]
    loader = AsyncPackedDataLoader(
        doc_source=lambda: ((np.asarray(d, dtype=np.int64), None) for _ in range(10) for d in raw_docs),
        max_tokens_per_batch=32, bos_id=tok.bos_id, max_seq_len=32, num_prefetch=2, pin_memory=USE_CUDA,
    )
    pre_cfg = PretrainConfig(
        model=_tiny_cfg(vocab_size=tok.vocab_size, dim=64, n_layers=2, ffn_dim=128, max_seq_len=32, mtp_steps=1, use_moe=True, num_experts=4, moe_ffn_dim=64),
        data=DataConfig(max_tokens_per_batch=32, max_seq_len=32),
        optim=OptimConfig(muon_lr=0.02, adamw_lr=1e-3),
        log=LogConfig(backend="console", log_interval=1),
        checkpoint=CheckpointConfig(dir=str(tmp_path / "ckpts"), save_interval=2, keep_last_n=2),
        max_steps=2, grad_accum_steps=1, use_fp8=False, use_fsdp2=False, seed=42, tokenizer_path=str(tok_path),
    )
    try:
        res = train_pretrain(pre_cfg, dataloader=loader, tokenizer=tok)
    finally:
        loader.close()
    assert res["step"] == 2 and math.isfinite(res["metrics"]["loss"]) and (tmp_path / "ckpts" / "latest" / "model.pt").exists()


@pytest.mark.skipif(not USE_CUDA, reason="CUDA required for static CUDA graphs")
def test_static_cuda_graph_pretrain_parity():
    set_seed(7)
    cfg = _tiny_cfg(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=256, max_seq_len=64, mtp_steps=1)
    m_eager = Transformer(cfg).to(device=DEVICE, dtype=torch.bfloat16)
    m_graph = Transformer(cfg).to(device=DEVICE, dtype=torch.bfloat16)
    m_graph.load_state_dict(m_eager.state_dict())

    runner = StaticCUDAGraphRunner(m_graph, max_tokens=64, max_seqlen=64, max_docs=8, grad_accum_steps=1, bos_id=0, device=DEVICE)
    batches = [
        pack_documents([(np.arange(1, 33, dtype=np.int64), None), (np.arange(5, 37, dtype=np.int64), None)], bos_id=0),
        pack_documents([(np.arange(10, 26, dtype=np.int64), None), (np.arange(20, 44, dtype=np.int64), None), (np.arange(30, 54, dtype=np.int64), None)], bos_id=0),
    ]
    for b in batches:
        for p in m_eager.parameters():
            p.grad = None
        out_e = m_eager(b["input_ids"].cuda(), b["position_ids"].cuda(), cu_seqlens=b["cu_seqlens"].cuda(), max_seqlen=64, prev_token_ids=b["prev_token_ids"].cuda(), labels=b["labels"].cuda(), bos_id=0)
        out_e["loss"].backward()
        if runner.graph is not None:
            for p in m_graph.parameters():
                if p.grad is not None:
                    p.grad.zero_()
        out_g = runner.run_microbatch(b)
        assert out_g is not None
        torch.testing.assert_close(out_g["loss"], out_e["loss"], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(m_graph.layers[0].attn.o_proj.weight.grad, m_eager.layers[0].attn.o_proj.weight.grad, rtol=2e-2, atol=2e-2)


def test_parallel_helpers_and_all_yaml_configs():
    root = Path(__file__).resolve().parents[1] / "configs"
    tok_c = load_config(TokenizerConfig, root / "tokenizer.yaml")
    pre = load_config(PretrainConfig, root / "pretrain.yaml", overrides=["max_steps=10", "model.dim=256"])
    sft = load_config(SFTConfig, root / "sft.yaml")
    dpo = load_config(DPOConfig, root / "dpo.yaml")
    grpo = load_config(GRPOConfig, root / "grpo.yaml")
    opd = load_config(OPDConfig, root / "opd.yaml")
    srv = load_config(ServeConfig, root / "serve.yaml")

    assert tok_c.vocab_size == 32768
    assert pre.max_steps == 10 and pre.model.dim == 256 and pre.model.use_moe is True
    assert sft.enable_thinking is True and dpo.beta == 0.1
    assert grpo.env.backend == "none"
    assert len(opd.teachers) == 3 and {t.env.backend for t in opd.teachers} == {"none", "verifiers", "harbor"}
    assert srv.precision == "bf16" and srv.use_speculative is True

    # Config dict roundtrip
    assert from_dict(EnvConfig, to_dict(grpo.env)) == grpo.env
    opd_rt = from_dict(OPDConfig, to_dict(opd))
    assert len(opd_rt.teachers) == len(opd.teachers) and opd_rt.teachers[0].env == opd.teachers[0].env

    # Parallel helpers (single-process state, CP batch sharding, PP layer slicing, EP/CP hooks)
    pstate = build_parallel_state(ParallelConfig())
    assert (pstate.dp_size, pstate.tp_size, pstate.ep_size, pstate.cp_size, pstate.pp_size) == (1, 1, 1, 1, 1)

    batch = {
        "input_ids": torch.arange(16), "labels": torch.arange(16),
        "position_ids": torch.arange(16), "prev_token_ids": torch.arange(16),
        "cu_seqlens": torch.tensor([0, 16], dtype=torch.int32), "max_seqlen": 16,
    }
    assert shard_batch_for_cp(batch, 0, 2)["input_ids"].tolist() == list(range(8))
    assert shard_batch_for_cp(batch, 1, 2)["input_ids"].tolist() == list(range(8, 16))

    moe_m = Transformer(_tiny_cfg(n_layers=4, use_loom=False, use_moe=True, num_experts=4, moe_ffn_dim=64))
    apply_expert_parallel(moe_m, ep_group=object(), ep_rank=1, ep_size=2)
    assert len(moe_m.layers[0].ffn.experts) == 2 and (moe_m.layers[0].ffn.expert_start, moe_m.layers[0].ffn.expert_end) == (2, 4)
    apply_context_parallel(moe_m, cp_group="fake_cp")
    assert moe_m.layers[0].attn.cp_group == "fake_cp"

    s, e = slice_layers_for_pp(moe_m, pp_rank=1, pp_size=2)
    assert (s, e) == (2, 4) and len(moe_m.layers) == 2

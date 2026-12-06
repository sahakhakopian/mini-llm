# Mini LLM

Minimal end-to-end LLM stack built from scratch in PyTorch with custom tokenizer, hyper-optimized transformer backbone including methods from the `modded-nanogpt` speedrun, ND parallelism, SFT, DPO, RLVR & Agentic RL (GRPO), Multi-Teacher On-Policy Distillation (MOPD), and a custom inference server with support for paged kv caching and speculative decoding. Runs on CUDA (with optional Triton and FlashAttention acceleration), MPS, and CPU.

---

## Architecture

- **Model**: Mixture of Experts (`use_moe`, routed + shared experts, aux-loss-free load-balancing bias + load/router z-loss), Loom Attention (`use_loom`, dual-stream matrix memory `M` with shift-norm, vertical read, and write), Learnable XSA (`use_xsa`), hybrid `SSSF` sliding-window attention, sparse attention gate, QK-Norm, RoPE, logit softcapping, ResFormer value embeddings, residual `x0` + U-Net skips, smear gate, bigram hash embeddings, SwiGLU (`gate_up_proj`), RMSNorm, and Multi-Token Prediction (`mtp_steps`).
- **Kernels**: Fused Triton kernels on CUDA (RMSNorm, QK-Norm+RoPE, SwiGLU, Softcap CE, XSA+Gate, Loom ShiftNorm/Read/Write, MoE Combine, FP8 train/infer, FP4 infer, Paged Attention) with automatic pure-PyTorch fallbacks on CPU/MPS/non-CUDA.
- **Optimizer**: Polar Express NorMuon (variance reduction + cautious weight decay) for 2D hidden weights paired with AdamW for embeddings, gates, routers, and 1D parameters under a WSD (`1-sqrt` or `cosine`) schedule.
- **Parallelism**: Composable 4D `DeviceMesh` ND parallelism supporting DDP/FSDP2, Tensor + Sequence Parallelism (TP/SP), Expert Parallelism (EP), Context Parallelism (CP), and GPipe Pipeline Parallelism (PP).

---

## Repository Layout

### Source (`src/mini_llm/`)

| File | Role |
| :--- | :--- |
| `__init__.py` | `mini-llm` CLI (`train-tokenizer`, `pretrain`, `sft`, `dpo`, `grpo`, `opd`, `serve`) |
| `config.py` | Typed dataclasses (`ModelConfig`, `ParallelConfig`, `EnvConfig`, stage configs) & `--override` loader |
| `model.py` | `Transformer`, `Attention`, `LoomAttention`, `MoELayer`, `SwiGLU`, `MTPHead`, `RMSNorm` |
| `kernels.py` | Fused Triton CUDA kernels and pure-PyTorch CPU/MPS fallbacks |
| `optim.py` | `MuonAdamW` (Polar Express NorMuon + AdamW) & `WSDScheduler` |
| `parallel.py` | Composable 4D `DeviceMesh` ND parallelism (FSDP2/DDP, TP+SP, EP, CP, PP) |
| `tokenizer.py` | Byte-level `BPETokenizer`, `TiktokenTokenizer` (`tiktoken:*`), strict ChatML template |
| `data.py` | Streaming/cached `AsyncPackedDataLoader` (`varlen` packing) & generic Hugging Face Hub loaders |
| `train_utils.py` | Distributed setup, FSDP2 wrapper, FP8 conversion, checkpointing, console/W&B `Logger` |
| `pretrain.py` | Pre-training loop with optional FP8, ND parallelism, and static CUDA Graphs |
| `sft.py` | Packed supervised fine-tuning with strict assistant-only loss masking |
| `dpo.py` | Direct Preference Optimization against a frozen reference policy |
| `envs.py` | Unified `RLEnvironment`: `OpenEnvClient`, `HarborEnv`, `NeMoGymEnv`, `VerifiersEnv`, `AutoRLEnv` |
| `grpo.py` | Multi-turn agentic rollout engine (`generate_env_rollouts`), verifiers, and clipped GRPO |
| `opd.py` | Multi-Teacher On-Policy Distillation via token-level reverse KL on student rollouts |
| `inference.py` | `InferenceEngine`, `PagedKVCache` (+ Loom `M` cache), `bf16`/`fp8`/`fp4` quantization, MTP decoding |
| `server.py` | FastAPI server exposing OpenAI & Anthropic compatible APIs and static Web UI |
| `static/` | Minimalist Web Chat UI (`index.html`, `styles.css`, `app.js`) |

### Configs (`configs/`)

| File | Stage |
| :--- | :--- |
| `tokenizer.yaml` | Byte-level BPE tokenizer training |
| `pretrain.yaml` | MoE + Loom + XSA pre-training |
| `sft.yaml` | Packed supervised fine-tuning |
| `dpo.yaml` | Direct preference optimization |
| `grpo.yaml` | Verifiable-reward & multi-turn agentic RL |
| `opd.yaml` | Multi-teacher on-policy distillation |
| `serve.yaml` | Quantized speculative API & Web UI server |

---

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
# Base install (CPU / MPS / standard PyTorch)
uv sync

# Optional CUDA kernels (Triton + FlashAttention)
uv sync --extra cuda
```

---

## Training Pipeline

All YAML configs support dotted CLI overrides via `--override key.subkey=value`. Replace placeholder dataset names (`org/...`) with any Hugging Face Hub dataset.

### 1. Tokenizer

Train a byte-level BPE tokenizer or use any built-in encoding (`--override tokenizer_path=tiktoken:gpt2`). Both enforce strict ChatML (`<|im_start|>role\n...<|im_end|>\n`) with `<think>`, `<tool_call>`, and `<tool_response>` tokens and assistant-only loss masking.

```bash
uv run mini-llm train-tokenizer --config configs/tokenizer.yaml \
  --override dataset_name=<org/dataset>
```

### 2. Pre-training

```bash
# Single device (CUDA, MPS, or CPU)
uv run mini-llm pretrain --config configs/pretrain.yaml \
  --override data.dataset_name=<org/dataset>

# Optional FP8 or dense static CUDA Graphs on CUDA
uv run mini-llm pretrain --config configs/pretrain.yaml \
  --override data.dataset_name=<org/dataset> use_fp8=true
uv run mini-llm pretrain --config configs/pretrain.yaml \
  --override data.dataset_name=<org/dataset> model.use_moe=false use_cuda_graphs=true

# Multi-device ND parallelism (dp_size auto-scales to world_size // (pp * cp * tp))
uv run torchrun --nproc_per_node=4 .venv/bin/mini-llm pretrain --config configs/pretrain.yaml \
  --override data.dataset_name=<org/dataset> parallel.use_fsdp2=true parallel.ep_size=4
```

### 3. SFT & 4. DPO

The data loader handles standard Hub schemas (`messages` with `tools`/`tool_calls`/`reasoning_content`/`loss`, ShareGPT `conversations`, `instruction`/`output`, `prompt`/`response`, `question`/`answer`) and preference pairs (`prompt`, `chosen`, `rejected`).

```bash
uv run mini-llm sft --config configs/sft.yaml \
  --override data.dataset_name=<org/sft-dataset>

uv run mini-llm dpo --config configs/dpo.yaml \
  --override data.dataset_name=<org/preference-dataset>
```

### 5. GRPO (RLVR & Agentic RL)

Runs single-turn RLVR (`env.backend=none`) or multi-turn agentic rollouts through any of the four Hugging Face RL environment backends (`openenv`, `harbor`, `nemo_gym`, `verifiers`, or `auto` to auto-detect), masking prompt and tool-observation tokens and optimizing verifiable rewards with clipped GRPO:

```bash
# Single-turn RLVR on a dataset
uv run mini-llm grpo --config configs/grpo.yaml \
  --override data.dataset_name=<org/rlvr-dataset> env.backend=none

# RL environment backends (openenv | harbor | nemo_gym | verifiers | auto)
uv run mini-llm grpo --config configs/grpo.yaml \
  --override env.backend=openenv env.base_url=http://localhost:8001 data.dataset_name=""
uv run mini-llm grpo --config configs/grpo.yaml \
  --override env.backend=harbor env.env_id=<org/taskset> env.max_turns=6
uv run mini-llm grpo --config configs/grpo.yaml \
  --override env.backend=nemo_gym env.base_url=http://localhost:11000 env.env_id=<org/tasks>
uv run mini-llm grpo --config configs/grpo.yaml \
  --override env.backend=verifiers env.env_id=<org/verifiers-env> data.dataset_name=""
uv run mini-llm grpo --config configs/grpo.yaml \
  --override env.backend=auto env.env_id=<org/env-or-space> data.dataset_name=""
```

### 6. Multi-Teacher On-Policy Distillation (OPD)

Distills multiple expert checkpoints back into one student by rolling out the student on-policy across each domain and minimizing token-level reverse KL against the matching specialist teacher:

```bash
uv run mini-llm opd --config configs/opd.yaml
# Keep specialist teachers in host RAM between scoring passes:
uv run mini-llm opd --config configs/opd.yaml --override offload_teachers_to_cpu=true
```

---

## Serving & Web UI

Launch the FastAPI server and Web Chat UI (`http://localhost:8000`) with configurable precision (`bf16` | `fp8` | `fp4`), Paged KV (+ Loom `M`) caching, and lossless MTP speculative decoding:

```bash
uv run mini-llm serve --config configs/serve.yaml \
  --override checkpoint_path=checkpoints/opd/latest precision=bf16
```

**Endpoints:**
- `GET /` — Minimalist Web Chat UI (`static/index.html`, `styles.css`, `app.js`)
- `POST /v1/chat/completions` — OpenAI Chat Completions API (streaming & non-streaming, `tools`, `tool_calls`, `reasoning_content`)
- `POST /v1/responses` — OpenAI Responses API (streaming & non-streaming, `function_call`, `reasoning`)
- `POST /v1/completions` — OpenAI Completions API (streaming & non-streaming)
- `POST /v1/messages`, `POST /v1/messages/count_tokens` — Anthropic Messages API (streaming & non-streaming, `thinking`, `tool_use`, `tool_result`)
- `GET /v1/models`, `GET /health`

---

## Testing

```bash
uv run pytest -v
```

from __future__ import annotations

import argparse
from importlib import import_module
from typing import Sequence

_COMMANDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("train-tokenizer", "configs/tokenizer.yaml", "Train a byte-level BPE tokenizer", "TokenizerConfig", "mini_llm.tokenizer", "BPETokenizer.train_from_hf"),
    ("pretrain", "configs/pretrain.yaml", "Run LLM pre-training", "PretrainConfig", "mini_llm.pretrain", "train_pretrain"),
    ("sft", "configs/sft.yaml", "Run supervised fine-tuning", "SFTConfig", "mini_llm.sft", "train_sft"),
    ("dpo", "configs/dpo.yaml", "Run Direct Preference Optimization", "DPOConfig", "mini_llm.dpo", "train_dpo"),
    ("grpo", "configs/grpo.yaml", "Run Group Relative Policy Optimization", "GRPOConfig", "mini_llm.grpo", "train_grpo"),
    ("opd", "configs/opd.yaml", "Run On-Policy Distillation", "OPDConfig", "mini_llm.opd", "train_opd"),
    ("serve", "configs/serve.yaml", "Serve model with FastAPI and Web UI", "ServeConfig", "mini_llm.server", "run_server"),
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mini-llm", description="LLM training and serving CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default_cfg, help_text, *_ in _COMMANDS:
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--config", default=default_cfg, help=f"YAML config path (default: {default_cfg})")
        sp.add_argument(
            "--override",
            action="extend",
            nargs="+",
            default=[],
            metavar="KEY=VAL",
            help="Dotted config overrides (e.g. max_steps=100 model.dim=256)",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    spec = {row[0]: row for row in _COMMANDS}[args.command]
    _, _, _, cfg_cls_name, mod_name, target = spec

    cfg_mod = import_module("mini_llm.config")
    cfg = cfg_mod.load_config(getattr(cfg_mod, cfg_cls_name), args.config, args.override or None)

    obj = import_module(mod_name)
    for attr in target.split("."):
        obj = getattr(obj, attr)
    obj(cfg)

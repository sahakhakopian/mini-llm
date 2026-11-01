from __future__ import annotations

import ast
import asyncio
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx

from mini_llm.config import EnvConfig

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class EnvStep:
    observation: str = ""
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)


def _schema(name: str, desc: str, props: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in props.items()},
                "required": list(props),
            },
        },
    }


def _tool_prompt(header: str, schemas: Sequence[dict[str, Any]]) -> str:
    return f"{header}\n<tools>\n{json.dumps(list(schemas))}\n</tools>" if schemas else header


def _wrap_responses(responses: Sequence[str]) -> str:
    return "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in responses)


def _stringify_obs(obs: Any) -> str:
    if obs is None or isinstance(obs, str):
        return obs or ""
    if isinstance(obs, dict):
        for k in ("text", "observation", "output", "message", "content"):
            if isinstance(obs.get(k), str) and obs[k]:
                return obs[k]
        return json.dumps(obs.get("result") if isinstance(obs.get("result"), dict) else obs, ensure_ascii=False)
    return str(obs)


def _run_sync(val: Any) -> Any:
    """Resolve an awaitable synchronously so sync and async environment hooks share one path."""
    if not inspect.isawaitable(val):
        return val
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(val)
    # Run inside a fresh thread loop if already inside an active event loop.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, val).result()


def run_python_sandbox(
    code: str, timeout_s: float = 2.0, cwd: str | Path | None = None, stdin_text: str | None = None
) -> tuple[bool, str]:
    """Execute Python in an isolated subprocess with a wall-clock timeout."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=stdin_text, capture_output=True, text=True, timeout=timeout_s, cwd=str(cwd) if cwd else None,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()[:2048]
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: exceeded {timeout_s:.1f}s"
    except Exception as exc:
        return False, f"ExecutionError: {exc}"


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse `<tool_call>...</tool_call>` blocks (JSON or Python dict)."""
    calls: list[dict[str, Any]] = []
    for raw in _TOOL_CALL_RE.findall(text):
        parsed = None
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(raw.strip())
                break
            except Exception:
                pass
        if isinstance(parsed, dict) and (name := parsed.get("name") or parsed.get("tool_name")):
            args = parsed.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"input": args}
            calls.append({"name": str(name), "arguments": args if isinstance(args, dict) else {}})
    return calls


def extract_python_code(text: str) -> str:
    body = text.split("</think>")[-1] if "</think>" in text else text
    matches = _CODE_BLOCK_RE.findall(body)
    return matches[-1].strip() if matches else body.strip()


def verify_code_solution(
    completion: str, tests: Sequence[str] | Sequence[dict[str, Any]], test_setup_code: str = "", timeout_s: float = 2.0
) -> float:
    """Verify extracted Python code against assertion strings or structured test cases."""
    code, setup = extract_python_code(completion), test_setup_code.strip()
    if not tests or not code:
        return 0.0
    if isinstance(tests[0], dict):
        for tc in tests[:16]:
            assert isinstance(tc, dict)
            if str(tc.get("type", "stdin_stdout")).lower() == "function_call" and tc.get("fn_name"):
                args = tc["input"] if isinstance(tc.get("input"), list) else [tc.get("input")]
                harness = f"{setup}\n\n{code}\n\nassert {tc['fn_name']}(*{args!r}) == {tc.get('output')!r}\n"
                if not run_python_sandbox(harness, timeout_s)[0]:
                    return 0.0
            else:
                script = f"{setup}\n\n{code}" if setup else code
                ok, out = run_python_sandbox(script, timeout_s, stdin_text=str(tc.get("input", "")))
                if not ok or out.strip() != str(tc.get("output", "")).strip():
                    return 0.0
        return 1.0
    script = "\n\n".join(p for p in (setup, code, "\n".join(str(t) for t in tests)) if p)
    return 1.0 if run_python_sandbox(script, timeout_s)[0] else 0.0


def resolve_hf_space_url(space_id: str) -> str:
    """Resolve `org/space` to `https://<org>-<space>.hf.space` (or pass through http(s) URLs)."""
    s = space_id.strip().rstrip("/")
    if s.startswith(("http://", "https://")):
        return s
    if "/" not in s:
        raise ValueError(f"Expected 'org/space' or http(s) URL, got: {space_id!r}")
    org, space = s.split("/", 1)
    return f"https://{org}-{space}.hf.space".lower().replace("_", "-")


class RLEnvironment:
    """Unified interface for single- and multi-turn RL environments."""

    def system_prompt(self) -> str: return ""
    def reset(self, example: dict[str, Any] | None = None) -> EnvStep: return EnvStep()
    def step(self, action_text: str) -> EnvStep: raise NotImplementedError
    def verify(self, trajectory_text: str, example: dict[str, Any] | None = None) -> float | None: return None
    def load_tasks(self, max_tasks: int | None = None) -> list[dict[str, Any]]: return []
    def clone(self) -> RLEnvironment: return self
    def close(self) -> None: pass
    def __enter__(self) -> RLEnvironment: return self
    def __exit__(self, *args: Any) -> None: self.close()



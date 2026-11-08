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


class _HTTPEnv(RLEnvironment):
    def __init__(
        self, base_url: str, env_id: str | None, timeout_s: float, extra: dict[str, Any] | None, auth: bool = False
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.env_id = env_id
        self.timeout_s = float(timeout_s)
        self.extra = dict(extra or {})
        headers = {"Accept": "application/json"}
        if auth and (tok := self.extra.get("token") or os.environ.get("HF_TOKEN")):
            headers["Authorization"] = f"Bearer {tok}"
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout_s, headers=headers)
        self._tools_schema: list[dict[str, Any]] = list(self.extra.get("tools_schema", []))

    def _post(self, path: str, payload: dict[str, Any], fallback: tuple[str, dict[str, Any]] | None = None) -> Any:
        resp = self._client.post(path, json=payload)
        if resp.status_code == 404 and fallback is not None:
            resp = self._client.post(fallback[0], json=fallback[1])
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def _step_calls(self, calls: list[dict[str, Any]], fn: Callable[[dict[str, Any]], EnvStep]) -> EnvStep:
        responses, reward, done, info = [], 0.0, False, {}
        for c in calls:
            res = fn(c)
            responses.append(res.observation)
            reward, done, info = reward + res.reward, done or res.done, res.info
            if done:
                break
        return EnvStep(_wrap_responses(responses), reward, done, {**info, "tool_calls": len(calls), "responses": responses})

    def close(self) -> None:
        self._client.close()


class OpenEnvClient(_HTTPEnv):
    """HTTP client for OpenEnv servers and hosted Spaces (`/reset`, `/step`, `/state`)."""

    def __init__(
        self,
        base_url: str | None = None,
        env_id: str | None = None,
        timeout_s: float = 30.0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not base_url and not env_id:
            raise ValueError("OpenEnvClient requires `base_url` or `env_id`.")
        super().__init__(base_url or resolve_hf_space_url(str(env_id)), env_id, timeout_s, extra, auth=True)
        self._episode_id: str | None = None
        self._total_reward, self._has_reward = 0.0, False

    def system_prompt(self) -> str:
        header = 'Emit OpenEnv tool actions using <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>.'
        return _tool_prompt(header, self._tools_schema)

    def _parse(self, data: Any) -> EnvStep:
        d = data if isinstance(data, dict) else {"observation": data}
        if isinstance(d.get("episode_id"), str):
            self._episode_id = d["episode_id"]
        raw_r = d.get("reward")
        if raw_r is not None:
            self._has_reward = True
        info = d["info"] if isinstance(d.get("info"), dict) else {}
        return EnvStep(
            observation=_stringify_obs(d.get("observation")),
            reward=float(raw_r) if raw_r is not None else 0.0,
            done=bool(d.get("done", False)),
            info={**info, "has_reward": raw_r is not None},
        )

    def reset(self, example: dict[str, Any] | None = None) -> EnvStep:
        self._episode_id, self._total_reward, self._has_reward = None, 0.0, False
        payload = {k: example[k] for k in ("seed", "task_id", "prompt", "metadata") if example and example.get(k) is not None}
        data = self._post("/reset", payload)
        if isinstance(data, dict) and isinstance(data.get("tools"), list):
            self._tools_schema = data["tools"]
        return self._parse(data)

    def step(self, action_text: str) -> EnvStep:
        # Dispatch structured <tool_call> blocks as `call_tool` actions; otherwise submit raw text.
        ep = {"episode_id": self._episode_id} if self._episode_id else {}
        if calls := parse_tool_calls(action_text):
            def _one(c: dict[str, Any]) -> EnvStep:
                action = {"type": "call_tool", "tool_name": c["name"], "name": c["name"], "arguments": c["arguments"]}
                res = self._parse(self._post("/step", {"action": action, **ep}))
                self._total_reward += res.reward
                return res
            return self._step_calls(calls, _one)
        if not (text := action_text.strip()):
            return EnvStep(done=True, info={"tool_calls": 0})
        res = self._parse(self._post("/step", {"action": {"text": text}, **ep}))
        self._total_reward += res.reward
        obs = _wrap_responses([res.observation]) if res.observation else ""
        return EnvStep(obs, res.reward, res.done, {**res.info, "tool_calls": 1})

    def state(self) -> dict[str, Any]:
        resp = self._client.get("/state", params={"episode_id": self._episode_id} if self._episode_id else None)
        resp.raise_for_status()
        return data if isinstance((data := resp.json()), dict) else {"state": data}

    def verify(self, trajectory_text: str, example: dict[str, Any] | None = None) -> float:
        return float(self._total_reward) if self._has_reward else 0.0

    def clone(self) -> OpenEnvClient:
        return OpenEnvClient(self.base_url, self.env_id, self.timeout_s, self.extra)


def _parse_harbor_reward(verifier_dir: Path) -> float | None:
    if (p := verifier_dir / "reward.json").is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, (int, float)):
            return float(d)
        if isinstance(d, dict):
            if "reward" in d:
                return float(d["reward"])
            nums = [float(v) for v in d.values() if isinstance(v, (int, float))]
            return sum(nums) / len(nums) if nums else None
    if (p := verifier_dir / "reward.txt").is_file():
        return float(p.read_text(encoding="utf-8").strip().splitlines()[-1])
    return None


class HarborEnv(RLEnvironment):
    """Harbor workspace RL environment (`instruction.md`, `task.toml`, `environment/`, `tests/`)."""

    _SCHEMAS = [
        _schema("bash", "Run a shell command in the workspace.", {"command": "string"}),
        _schema("python", "Execute Python code in the workspace.", {"code": "string"}),
        _schema("write_file", "Write text to a relative workspace path.", {"path": "string", "content": "string"}),
    ]

    def __init__(
        self,
        env_id: str | None = None,
        timeout_s: float = 30.0,
        use_docker: bool = False,
        extra: dict[str, Any] | None = None,
        _resolved_root: Path | None = None,
    ) -> None:
        self.env_id, self.timeout_s, self.use_docker, self.extra = env_id, float(timeout_s), bool(use_docker), dict(extra or {})
        self._root_dir = _resolved_root
        if self._root_dir is None and env_id:
            if (p := Path(env_id)).exists():
                self._root_dir = p.resolve()
            else:
                from huggingface_hub import snapshot_download

                rtype = str(self.extra.get("repo_type", "dataset"))
                self._root_dir = Path(snapshot_download(repo_id=env_id, repo_type=rtype)).resolve()
        if not self._root_dir:
            self._task_dirs: list[Path] = []
        elif (self._root_dir / "instruction.md").is_file():
            self._task_dirs = [self._root_dir]
        else:
            self._task_dirs = sorted(p.parent for p in self._root_dir.rglob("instruction.md") if p.is_file())
        self._task_dir = self._tmp_root = self._workspace = self._logs_dir = None

    def load_tasks(self, max_tasks: int | None = None) -> list[dict[str, Any]]:
        return [
            {
                "prompt": (d / "instruction.md").read_text(encoding="utf-8").strip(),
                "task_dir": str(d), "task_id": d.name, "task_type": "harbor",
                "metadata": tomllib.loads((d / "task.toml").read_text(encoding="utf-8")) if (d / "task.toml").is_file() else {},
            }
            for d in (self._task_dirs[:max_tasks] if max_tasks is not None else self._task_dirs)
        ]

    def system_prompt(self) -> str:
        header = 'Solve the task in the workspace using <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
        return _tool_prompt(header, self._SCHEMAS)

    def reset(self, example: dict[str, Any] | None = None) -> EnvStep:
        self.close()
        tdir = (example or {}).get("task_dir")
        self._task_dir = Path(tdir).resolve() if tdir else (self._task_dirs[0] if self._task_dirs else None)
        if self._task_dir is None:
            raise ValueError("HarborEnv requires a task directory or example['task_dir'].")
        self._tmp_root = Path(tempfile.mkdtemp(prefix="harbor_ep_"))
        self._workspace, self._logs_dir = self._tmp_root / "workspace", self._tmp_root / "logs" / "verifier"
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        if (env_dir := self._task_dir / "environment").is_dir():
            for child in env_dir.iterdir():
                if child.name != "Dockerfile":
                    dst = self._workspace / child.name
                    shutil.copytree(child, dst, dirs_exist_ok=True) if child.is_dir() else shutil.copy2(child, dst)
        return EnvStep(info={"task_dir": str(self._task_dir), "workspace": str(self._workspace)})

    def step(self, action_text: str) -> EnvStep:
        if self._workspace is None:
            raise RuntimeError("HarborEnv.step() called before reset().")
        if not (calls := parse_tool_calls(action_text)):
            return EnvStep(done=True, info={"tool_calls": 0})
        responses: list[str] = []
        env_vars = {**os.environ, "WORKSPACE": str(self._workspace), "VERIFIER_LOGS_DIR": str(self._logs_dir)}
        for c in calls:
            name, args = c["name"], c["arguments"]
            if name in ("bash", "shell", "terminal"):
                cmd = str(args.get("command") or args.get("cmd") or args.get("input") or "")
                try:
                    proc = subprocess.run(
                        ["bash", "-lc", cmd], capture_output=True, text=True,
                        timeout=self.timeout_s, cwd=str(self._workspace), env=env_vars,
                    )
                    responses.append((proc.stdout + proc.stderr).strip()[:2048] or ("OK" if proc.returncode == 0 else "Error"))
                except subprocess.TimeoutExpired:
                    responses.append(f"TimeoutError: exceeded {self.timeout_s:.1f}s")
            elif name == "python":
                code = str(args.get("code") or args.get("input") or "")
                ok, out = run_python_sandbox(code, self.timeout_s, cwd=self._workspace)
                responses.append(out or ("OK" if ok else "Error"))
            elif name == "write_file":
                rel, content = str(args.get("path") or ""), str(args.get("content") or "")
                try:
                    # Enforce sandbox boundary so relative paths cannot write outside the episode workspace.
                    target = (self._workspace / rel).resolve()
                    if not target.is_relative_to(self._workspace.resolve()):
                        raise ValueError("Path escapes workspace")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    responses.append(f"Wrote {len(content)} bytes to {rel}")
                except Exception as exc:
                    responses.append(f"Error: {exc}")
            else:
                responses.append(f"Unknown tool: {name!r}")
        return EnvStep(_wrap_responses(responses), 0.0, False, {"tool_calls": len(calls), "responses": responses})

    def verify(self, trajectory_text: str, example: dict[str, Any] | None = None) -> float:
        if not (self._task_dir and self._workspace and self._logs_dir and self._tmp_root):
            return 0.0
        tests_dir = self._task_dir / "tests"
        if not tests_dir.is_dir():
            return 0.0
        try:
            if (tests_dir / "test.sh").is_file():
                tmp_tests = self._tmp_root / "tests"
                shutil.copytree(tests_dir, tmp_tests, dirs_exist_ok=True)
                tmp_sh = tmp_tests / "test.sh"
                # Rewrite container paths so standard Harbor test scripts execute in the temp workspace.
                script = tmp_sh.read_text(encoding="utf-8")
                script = script.replace("/logs/verifier", str(self._logs_dir)).replace("/tests", str(tmp_tests))
                tmp_sh.write_text(script, encoding="utf-8")
                env_vars = {
                    **os.environ, "WORKSPACE": str(self._workspace),
                    "TESTS_DIR": str(tmp_tests), "VERIFIER_LOGS_DIR": str(self._logs_dir),
                }
                proc = subprocess.run(
                    ["bash", str(tmp_sh)], capture_output=True, text=True,
                    timeout=self.timeout_s, cwd=str(self._workspace), env=env_vars,
                )
                parsed = _parse_harbor_reward(self._logs_dir)
                return max(0.0, min(1.0, parsed)) if parsed is not None else (1.0 if proc.returncode == 0 else 0.0)
            if list(tests_dir.glob("test_*.py")):
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", str(tests_dir)],
                    capture_output=True, timeout=self.timeout_s, cwd=str(self._workspace),
                )
                return 1.0 if proc.returncode == 0 else 0.0
        except Exception:
            return 0.0
        return 0.0

    def clone(self) -> HarborEnv:
        return HarborEnv(self.env_id, self.timeout_s, self.use_docker, self.extra, _resolved_root=self._root_dir)

    def close(self) -> None:
        if self._tmp_root and self._tmp_root.exists():
            shutil.rmtree(self._tmp_root, ignore_errors=True)
        self._tmp_root = self._workspace = self._logs_dir = None


class NeMoGymEnv(_HTTPEnv):
    """HTTP client for NeMo Gym Resources Servers (`/seed_session`, tool endpoints, `/verify`)."""

    def __init__(
        self,
        base_url: str | None = None,
        env_id: str | None = None,
        tools: Sequence[str] = (),
        timeout_s: float = 30.0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("NeMoGymEnv requires `base_url`.")
        super().__init__(base_url, env_id, timeout_s, extra)
        self.tools, self.session_id, self._example = tuple(tools), uuid.uuid4().hex, {}

    def system_prompt(self) -> str:
        schemas = self._tools_schema or [{"type": "function", "function": {"name": t}} for t in self.tools]
        return _tool_prompt('Call NeMo Gym tools with <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>.', schemas)

    def load_tasks(self, max_tasks: int | None = None) -> list[dict[str, Any]]:
        if not self.env_id:
            return []
        from datasets import load_dataset

        split = str(self.extra.get("split", "train"))
        ds = load_dataset(self.env_id, self.extra.get("dataset_config"), split=split, streaming=True)
        tasks = []
        for idx, row in enumerate(ds):
            if max_tasks is not None and len(tasks) >= max_tasks:
                break
            prompt = row.get("prompt") or row.get("problem") or row.get("question")
            if not prompt and isinstance(row.get("responses_create_params"), dict):
                inp = row["responses_create_params"].get("input", [])
                prompt = inp[0].get("content", "") if isinstance(inp, list) and inp else ""
            if prompt:
                tasks.append({
                    "prompt": str(prompt).strip(),
                    "answer": str(row.get("answer") or row.get("ground_truth") or ""),
                    "task_id": str(row.get("task_id") or row.get("id") or idx),
                    "task_type": "nemo_gym",
                    "verifier_metadata": row.get("verifier_metadata") or {},
                })
        return tasks

    def reset(self, example: dict[str, Any] | None = None) -> EnvStep:
        self.session_id, self._example = uuid.uuid4().hex, dict(example or {})
        payload = {
            "resources_session_id": self.session_id,
            "task_id": str(self._example.get("task_id") or self._example.get("id") or self.session_id),
            "task_data": self._example,
            "verifier_metadata": self._example.get("verifier_metadata") or {"answer": self._example.get("answer", "")},
        }
        data = self._post("/seed_session", payload, fallback=("/reset", payload))
        if isinstance(data, dict):
            if isinstance(data.get("resources_session_id"), str):
                self.session_id = data["resources_session_id"]
            if isinstance(data.get("tools"), list):
                self._tools_schema = data["tools"]
            return EnvStep(_stringify_obs(data.get("observation")), 0.0, False, data)
        return EnvStep()

    def step(self, action_text: str) -> EnvStep:
        if not (calls := parse_tool_calls(action_text)):
            return EnvStep(done=True, info={"tool_calls": 0})

        def _one(c: dict[str, Any]) -> EnvStep:
            # NeMo Gym exposes tools at `/<tool>`, with `/step` as a generic 404 fallback.
            tool, args = c["name"].lstrip("/"), dict(c["arguments"])
            fb = ("/step", {"resources_session_id": self.session_id, "tool_name": tool, "arguments": args})
            data = self._post(f"/{tool}", {"resources_session_id": self.session_id, **args}, fallback=fb)
            if isinstance(data, dict):
                obs = _stringify_obs(data.get("observation", data.get("result", data)))
                reward = float(data["reward"]) if data.get("reward") is not None else 0.0
                return EnvStep(obs, reward, bool(data.get("done", False)))
            return EnvStep(str(data))

        return self._step_calls(calls, _one)

    def verify(self, trajectory_text: str, example: dict[str, Any] | None = None) -> float:
        # Score the completed trajectory via NeMo Gym's OpenAI Responses `/verify` contract.
        ex = example if example is not None else self._example
        msg = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": trajectory_text}]}
        data = self._post("/verify", {
            "resources_session_id": self.session_id,
            "responses_create_params": {
                "model": str(self.extra.get("model", "mini-llm")),
                "input": [{"role": "user", "content": str(ex.get("prompt", ""))}],
            },
            "response": {"id": f"resp_{self.session_id}", "output": [msg], "output_text": trajectory_text},
            "ground_truth": ex.get("answer", ex.get("ground_truth", "")),
            "verifier_metadata": ex.get("verifier_metadata", {}),
        })
        return float(data["reward"]) if isinstance(data, dict) and data.get("reward") is not None else 0.0

    def clone(self) -> NeMoGymEnv:
        return NeMoGymEnv(self.base_url, self.env_id, self.tools, self.timeout_s, self.extra)


def _load_verifiers_module(path: Path) -> Any:
    """Locate and import a Python file exporting `load_environment`."""
    candidates = [path] if path.is_file() else sorted(path.rglob("*.py"))
    for fp in candidates:
        if fp.name.startswith("test_"):
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "def load_environment" not in text:
            continue
        mod_name = f"_verifiers_env_{uuid.uuid4().hex[:8]}"
        spec = importlib.util.spec_from_file_location(mod_name, fp)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if callable(getattr(mod, "load_environment", None)):
                return mod
    raise FileNotFoundError(f"No Python module defining `load_environment` found under {path}")


class VerifiersEnv(RLEnvironment):
    """Adapter for `verifiers` RL environments (SingleTurnEnv, MultiTurnEnv, ToolEnv, Rubric)."""

    def __init__(self, env_id: str | None = None, timeout_s: float = 30.0, extra: dict[str, Any] | None = None) -> None:
        self.env_id, self.timeout_s, self.extra = env_id, float(timeout_s), dict(extra or {})
        self._vf_env = self.extra.get("env")
        self._example: dict[str, Any] = {}
        self._messages: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {}

    def _get_env(self) -> Any:
        if self._vf_env is not None:
            return self._vf_env
        if not self.env_id:
            raise ValueError("VerifiersEnv requires `env_id` or `extra={'env': ...}`.")
        env_kwargs = dict(self.extra.get("env_kwargs") or {})
        try:
            import verifiers as vf

            if callable(getattr(vf, "load_environment", None)):
                self._vf_env = vf.load_environment(self.env_id, **env_kwargs)
                return self._vf_env
        except Exception:
            pass
        p = Path(self.env_id)
        if p.exists():
            self._vf_env = _load_verifiers_module(p).load_environment(**env_kwargs)
            return self._vf_env
        if "/" in self.env_id:
            from huggingface_hub import snapshot_download

            repo_dir = Path(snapshot_download(
                repo_id=self.env_id,
                repo_type=str(self.extra.get("repo_type", "dataset")),
                token=self.extra.get("token") or os.environ.get("HF_TOKEN"),
            ))
            self._vf_env = _load_verifiers_module(repo_dir).load_environment(**env_kwargs)
            return self._vf_env
        mod = importlib.import_module(self.env_id.replace("-", "_"))
        self._vf_env = mod.load_environment(**env_kwargs)
        return self._vf_env

    def system_prompt(self) -> str:
        vf_env = self._get_env()
        header = str(getattr(vf_env, "system_prompt", "") or "").strip()
        schemas = list(getattr(vf_env, "oai_tools", None) or [])
        if not schemas and isinstance(getattr(vf_env, "tools", None), (list, tuple)):
            for t in vf_env.tools:
                if isinstance(t, dict):
                    schemas.append(t)
                elif callable(t):
                    schemas.append({"type": "function", "function": {"name": t.__name__, "description": (t.__doc__ or "").strip()}})
        if schemas and not header:
            header = 'Call tools using <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
        return _tool_prompt(header, schemas)

    def load_tasks(self, max_tasks: int | None = None) -> list[dict[str, Any]]:
        vf_env = self._get_env()
        get_ds = getattr(vf_env, "get_dataset", None)
        ds = get_ds(n=max_tasks) if callable(get_ds) and "n" in inspect.signature(get_ds).parameters else (get_ds() if callable(get_ds) else getattr(vf_env, "dataset", []))
        tasks: list[dict[str, Any]] = []
        for idx, row in enumerate(ds or ()):
            if max_tasks is not None and len(tasks) >= max_tasks:
                break
            raw_prompt = row.get("prompt") or row.get("question") or row.get("problem") or ""
            if isinstance(raw_prompt, list):
                prompt = "\n".join(str(m.get("content", "")) for m in raw_prompt if isinstance(m, dict) and m.get("role") != "system").strip()
            else:
                prompt = str(raw_prompt).strip()
            if prompt:
                tasks.append({
                    "prompt": prompt,
                    "answer": str(row.get("answer") or row.get("ground_truth") or ""),
                    "info": row.get("info") if isinstance(row.get("info"), dict) else {},
                    "task_id": str(row.get("task_id") or row.get("id") or idx),
                    "task_type": "verifiers",
                })
        return tasks

    def reset(self, example: dict[str, Any] | None = None) -> EnvStep:
        self._get_env()
        self._example = dict(example or {})
        prompt = str(self._example.get("prompt", ""))
        self._messages = [{"role": "user", "content": prompt}] if prompt else []
        self._state = {
            "prompt": list(self._messages),
            "answer": str(self._example.get("answer", "")),
            "info": dict(self._example.get("info") or {}),
            "turn": 0,
        }
        return EnvStep()

    def step(self, action_text: str) -> EnvStep:
        vf_env = self._get_env()
        calls = parse_tool_calls(action_text)
        asst_msg: dict[str, Any] = {"role": "assistant", "content": action_text}
        if calls:
            # Expose parsed ChatML tool calls in OpenAI format so verifiers ToolEnv can execute them.
            asst_msg["tool_calls"] = [
                {"id": f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for i, c in enumerate(calls)
            ]
        self._messages.append(asst_msg)
        self._state["turn"] = int(self._state.get("turn", 0)) + 1

        is_done_fn = getattr(vf_env, "is_completed", None)
        if callable(is_done_fn) and bool(_run_sync(is_done_fn(self._messages, self._state))):
            return EnvStep(done=True, info={"tool_calls": len(calls)})

        env_resp_fn = getattr(vf_env, "env_response", None)
        if not callable(env_resp_fn):
            return EnvStep(done=True, info={"tool_calls": len(calls)})

        res = _run_sync(env_resp_fn(self._messages, self._state))
        if isinstance(res, tuple) and len(res) == 2:
            env_msgs, new_state = res
            if isinstance(new_state, dict):
                self._state = new_state
        else:
            env_msgs = res
        env_msgs = [env_msgs] if isinstance(env_msgs, dict) else list(env_msgs or [])
        self._messages.extend(env_msgs)

        obs_parts = [_stringify_obs(m.get("content", m)) for m in env_msgs if m]
        if not obs_parts:
            return EnvStep(done=True, info={"tool_calls": len(calls)})
        is_tool = any(isinstance(m, dict) and m.get("role") == "tool" for m in env_msgs)
        obs = _wrap_responses(obs_parts) if is_tool else "\n".join(obs_parts)
        done = bool(_run_sync(is_done_fn(self._messages, self._state))) if callable(is_done_fn) else False
        return EnvStep(obs, 0.0, done, {"tool_calls": len(calls), "responses": obs_parts})

    def verify(self, trajectory_text: str, example: dict[str, Any] | None = None) -> float:
        vf_env = self._get_env()
        rubric = getattr(vf_env, "rubric", None)
        if rubric is None:
            return 0.0
        ex = example if example is not None else self._example
        prompt = self._state.get("prompt") or [{"role": "user", "content": str(ex.get("prompt", ""))}]
        completion = self._messages[len(prompt):] if len(self._messages) > len(prompt) else [{"role": "assistant", "content": trajectory_text}]
        answer = str(ex.get("answer", self._state.get("answer", "")))
        info = ex.get("info") if isinstance(ex.get("info"), dict) else self._state.get("info", {})

        score_fn = getattr(rubric, "score_rollout", None)
        if callable(score_fn):
            out = _run_sync(score_fn(prompt=prompt, completion=completion, answer=answer, state=self._state, info=info))
            if isinstance(out, (int, float)):
                return float(out)
            if isinstance(out, dict):
                return float(out.get("reward", 0.0))
            if hasattr(out, "reward"):
                return float(out.reward)

        funcs = list(getattr(rubric, "reward_funcs", None) or [])
        weights = list(getattr(rubric, "reward_weights", None) or [1.0] * len(funcs))
        total = 0.0
        ctx = {"prompt": prompt, "completion": completion, "answer": answer, "state": self._state, "info": info, "parser": getattr(rubric, "parser", None)}
        for fn, w in zip(funcs, weights):
            params = inspect.signature(fn).parameters
            kwargs = {k: v for k, v in ctx.items() if k in params}
            total += float(w) * float(_run_sync(fn(**kwargs)))
        return total

    def clone(self) -> VerifiersEnv:
        return VerifiersEnv(self.env_id, self.timeout_s, {**self.extra, "env": self._vf_env})


def AutoRLEnv(env_cfg: EnvConfig) -> RLEnvironment:
    """Auto-detect the RL environment backend (`openenv`, `harbor`, `nemo_gym`, or `verifiers`)."""
    env_id = env_cfg.env_id
    if not env_id:
        if env_cfg.base_url:
            return OpenEnvClient(base_url=env_cfg.base_url, timeout_s=env_cfg.timeout_s, extra=env_cfg.extra)
        raise ValueError("AutoRLEnv (`backend='auto'`) requires `env_id` or `base_url`.")
    p = Path(env_id)
    if p.exists():
        if p.is_file() and p.suffix == ".py":
            return VerifiersEnv(env_id, env_cfg.timeout_s, env_cfg.extra)
        if (p / "instruction.md").is_file() or any(p.rglob("instruction.md")):
            return HarborEnv(env_id, env_cfg.timeout_s, env_cfg.use_docker, env_cfg.extra)
        return VerifiersEnv(env_id, env_cfg.timeout_s, env_cfg.extra)
    if env_id.startswith(("http://", "https://")):
        return OpenEnvClient(base_url=env_id, timeout_s=env_cfg.timeout_s, extra=env_cfg.extra)
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=env_cfg.extra.get("token") or os.environ.get("HF_TOKEN"))
        try:
            sinfo = api.space_info(env_id)
            host = env_cfg.base_url or getattr(sinfo, "host", None) or resolve_hf_space_url(env_id)
            return OpenEnvClient(host, env_id, env_cfg.timeout_s, env_cfg.extra)
        except Exception:
            dinfo = api.dataset_info(env_id, files_metadata=False)
            tags = {t.lower() for t in (dinfo.tags or [])}
            files = [s.rfilename for s in (dinfo.siblings or [])]
            if "verifiers" in tags or "vf" in tags:
                return VerifiersEnv(env_id, env_cfg.timeout_s, {**env_cfg.extra, "repo_type": "dataset"})
            if "nemo-gym" in tags or "nemo_gym" in tags:
                return NeMoGymEnv(env_cfg.base_url, env_id, env_cfg.tools, env_cfg.timeout_s, env_cfg.extra)
            if "harbor" in tags or any(f.endswith(("instruction.md", "task.toml")) for f in files):
                return HarborEnv(env_id, env_cfg.timeout_s, env_cfg.use_docker, {**env_cfg.extra, "repo_type": "dataset"})
    except Exception:
        pass
    if "/" not in env_id:
        return VerifiersEnv(env_id, env_cfg.timeout_s, env_cfg.extra)
    return OpenEnvClient(env_cfg.base_url or resolve_hf_space_url(env_id), env_id, env_cfg.timeout_s, env_cfg.extra)


def build_env(env_cfg: EnvConfig | None) -> RLEnvironment | None:
    """Construct the configured RL environment, or None when backend == 'none'."""
    if env_cfg is None or env_cfg.backend == "none":
        return None
    factories = {
        "openenv": lambda: OpenEnvClient(env_cfg.base_url, env_cfg.env_id, env_cfg.timeout_s, env_cfg.extra),
        "harbor": lambda: HarborEnv(env_cfg.env_id, env_cfg.timeout_s, env_cfg.use_docker, env_cfg.extra),
        "nemo_gym": lambda: NeMoGymEnv(env_cfg.base_url, env_cfg.env_id, env_cfg.tools, env_cfg.timeout_s, env_cfg.extra),
        "verifiers": lambda: VerifiersEnv(env_cfg.env_id, env_cfg.timeout_s, env_cfg.extra),
        "auto": lambda: AutoRLEnv(env_cfg),
    }
    if env_cfg.backend not in factories:
        raise ValueError(f"Unknown RL environment backend: {env_cfg.backend!r}")
    return factories[env_cfg.backend]()

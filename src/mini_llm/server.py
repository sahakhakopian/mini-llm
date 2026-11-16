from __future__ import annotations

import html
import json
from pathlib import Path
import time
import uuid
from typing import Any, Iterator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from mini_llm.config import ServeConfig
from mini_llm.envs import parse_tool_calls
from mini_llm.inference import InferenceEngine

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class _AllowExtra(BaseModel):
    model_config = ConfigDict(extra="allow")


class _SamplingReq(_AllowExtra):
    model: str = "mini-llm"
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 0
    stream: bool = False


class ChatMessage(_AllowExtra):
    role: str
    content: Any = ""
    thinking: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(_SamplingReq):
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    enable_thinking: bool = True


class CompletionRequest(_SamplingReq):
    prompt: str
    max_tokens: int = Field(default=256, ge=1)
    stop: str | list[str] | None = None


class AnthropicCountTokensRequest(_AllowExtra):
    model: str = "mini-llm"
    messages: list[dict[str, Any]]
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    thinking: dict[str, Any] | None = None


class AnthropicMessagesRequest(AnthropicCountTokensRequest, _SamplingReq):
    max_tokens: int = Field(default=1024, ge=1)
    stop_sequences: list[str] | None = None


class ResponsesRequest(_SamplingReq):
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    tools: list[dict[str, Any]] | None = None
    max_output_tokens: int | None = Field(default=None, ge=1)
    reasoning: dict[str, Any] | None = None


def _uid(prefix: str, n: int = 12) -> str:
    return f"{prefix}{uuid.uuid4().hex[:n]}"


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _ev(event: str, **payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps({'type': event, **payload})}\n\n"


def _stops(stop: str | list[str] | None) -> list[str]:
    return [] if not stop else ([stop] if isinstance(stop, str) else [s for s in stop if s])


def _clip_stops(text: str, stops: list[str]) -> tuple[str, bool]:
    hits = [idx for s in stops if (idx := text.find(s)) != -1]
    return (text[: min(hits)], True) if hits else (text, False)


def _wrap_tool_resp(text: str) -> str:
    s = text.strip()
    return s if s.startswith("<tool_response>") and s.endswith("</tool_response>") else f"<tool_response>\n{s}\n</tool_response>"


def _fmt_tool_calls(tool_calls: list[dict[str, Any]] | None) -> str:
    blocks = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        if not (name := fn.get("name")):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        blocks.append(f"<tool_call>\n{json.dumps({'name': str(name), 'arguments': args}, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def _with_tools(messages: list[dict[str, str]], tools: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    # Normalize OpenAI Chat, OpenAI Responses, and Anthropic tool schemas into a <tools> system prefix.
    specs = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            specs.append(t)
        elif "name" in t:
            params = t.get("input_schema") if "input_schema" in t else t.get("parameters")
            specs.append({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": params or {}}})
    if not specs:
        return messages
    prefix = f"<tools>\n{json.dumps(specs, ensure_ascii=False)}\n</tools>"
    if messages and messages[0].get("role") == "system":
        cur = messages[0].get("content", "")
        messages[0] = {**messages[0], "content": f"{prefix}\n\n{cur}" if cur else prefix}
        return messages
    return [{"role": "system", "content": prefix}, *messages]


def _extract_blocks(raw: Any) -> tuple[list[str], list[str], list[dict[str, Any]], list[str]]:
    if raw is None:
        return [], [], [], []
    if isinstance(raw, str):
        return ([raw] if raw else []), [], [], []
    if not isinstance(raw, list):
        return [str(raw)], [], [], []
    texts, thinks, calls, results = [], [], [], []
    for blk in raw:
        if isinstance(blk, str):
            texts.append(blk)
        elif isinstance(blk, dict):
            bt = str(blk.get("type", "")).lower()
            if bt in ("thinking", "reasoning") and (v := blk.get("thinking") or blk.get("text") or blk.get("content")):
                thinks.append(str(v))
            elif bt == "tool_use":
                calls.append({"name": blk.get("name", ""), "arguments": blk.get("input", {})})
            elif bt == "tool_result":
                results.append(_wrap_tool_resp("\n".join(_extract_blocks(blk.get("content", ""))[0])))
            elif v := blk.get("text") or blk.get("content"):
                texts.append(str(v))
    return texts, thinks, calls, results


def _append_msg(out: list[dict[str, str]], role: str, texts: list[str], thinks: list[str], calls: list[dict[str, Any]]) -> None:
    body = "\n".join(texts).strip() if calls else "\n".join(texts)
    if calls:
        tc = _fmt_tool_calls(calls)
        body = f"{body}\n{tc}".strip() if body else tc
    item = {"role": role, "content": _wrap_tool_resp(body) if role == "tool" else body}
    if role == "assistant" and (think := "\n".join(thinks).strip()):
        item["thinking"] = think
    out.append(item)


def _openai_to_chatml(messages: list[ChatMessage], tools: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    role_map = {"developer": "system", "observation": "tool", "function": "tool"}
    out: list[dict[str, str]] = []
    for m in messages:
        role = role_map.get(m.role.strip().lower(), m.role.strip().lower())
        texts, thinks, calls, results = _extract_blocks(m.content)
        think = m.thinking or m.reasoning_content
        _append_msg(out, role, [*texts, *results], [think] if think else thinks, [*(m.tool_calls or []), *calls] if role == "assistant" else [])
    return _with_tools(out, tools)


def _anthropic_to_chatml(messages: list[dict[str, Any]], system: Any, tools: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    sys_text = "\n".join(_extract_blocks(system)[0]).strip()
    out = [{"role": "system", "content": sys_text}] if sys_text else []
    for m in messages:
        role = str(m.get("role", "user")).strip().lower()
        texts, thinks, calls, results = _extract_blocks(m.get("content", ""))
        if role == "user" and results:
            # Anthropic embeds tool_result blocks inside user messages; split into ChatML tool turns.
            out.extend({"role": "tool", "content": r} for r in results)
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        else:
            _append_msg(out, role, texts, thinks, calls)
    return _with_tools(out, tools)


def _responses_to_chatml(inp: str | list[dict[str, Any]], instructions: str | None, tools: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    out = [{"role": "system", "content": instructions.strip()}] if instructions and instructions.strip() else []
    if isinstance(inp, str):
        out.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue
            itype = item.get("type", "message")
            if itype == "function_call":
                out.append({"role": "assistant", "content": _fmt_tool_calls([{"name": item.get("name", ""), "arguments": item.get("arguments", "{}")}])})
            elif itype == "function_call_output":
                out.append({"role": "tool", "content": _wrap_tool_resp(str(item.get("output", "")))})
            elif itype != "reasoning":
                role = str(item.get("role", "user")).strip().lower()
                out.append({"role": "system" if role == "developer" else role, "content": "\n".join(_extract_blocks(item.get("content", ""))[0])})
    return _with_tools(out, tools)


class _StreamTagSplitter:
    """Incrementally splits streamed text into ('thinking' | 'text' | 'tool_call', payload) events."""

    def __init__(self, start_in_think: bool = False, parse_tools: bool = False) -> None:
        self.state = "think" if start_in_think else "text"
        self.parse_tools = parse_tools
        self.buf = ""
        self._checked_open = not start_in_think

    def _emit_safe(self, kind: str, tags: tuple[str, ...], events: list[tuple[str, Any]]) -> None:
        # Retain any trailing suffix that could be the prefix of an opening/closing tag across chunk boundaries.
        keep = max((k for t in tags for k in range(1, min(len(self.buf), len(t) - 1) + 1) if self.buf.endswith(t[:k])), default=0)
        if (safe := len(self.buf) - keep) > 0:
            events.append((kind, self.buf[:safe]))
            self.buf = self.buf[safe:]

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self.buf += chunk
        events: list[tuple[str, Any]] = []
        while self.buf:
            if self.state == "think":
                if not self._checked_open:
                    if len(self.buf) < 7 and "<think>".startswith(self.buf):
                        break
                    self._checked_open, self.buf = True, self.buf.removeprefix("<think>")
                if (idx := self.buf.find("</think>")) != -1:
                    if idx > 0:
                        events.append(("thinking", self.buf[:idx]))
                    self.buf, self.state = self.buf[idx + 8 :].lstrip("\n"), "text"
                    continue
                self._emit_safe("thinking", ("</think>",), events)
                break
            if self.state == "tool":
                if (idx := self.buf.find("</tool_call>")) != -1:
                    raw = f"<tool_call>{self.buf[:idx]}</tool_call>"
                    self.buf, self.state = self.buf[idx + 12 :], "text"
                    parsed = parse_tool_calls(raw)
                    events.extend(("tool_call", tc) for tc in parsed) if parsed else events.append(("text", raw))
                    continue
                break
            tags = ("<think>", "<tool_call>") if self.parse_tools else ("<think>",)
            if hits := [(pos, t) for t in tags if (pos := self.buf.find(t)) != -1]:
                idx, tag = min(hits)
                if idx > 0:
                    events.append(("text", self.buf[:idx]))
                self.buf, self.state, self._checked_open = self.buf[idx + len(tag) :], ("think" if tag == "<think>" else "tool"), True
                continue
            self._emit_safe("text", tags, events)
            break
        return events

    def flush(self) -> list[tuple[str, Any]]:
        if not self.buf:
            return []
        rem, self.buf = self.buf, ""
        return [("thinking", rem)] if self.state == "think" else [("text", ("<tool_call>" + rem) if self.state == "tool" else rem)]


def _split_output(raw: str, start_in_think: bool, parse_tools: bool, id_prefix: str = "call_") -> tuple[str, str, list[dict[str, Any]]]:
    s = _StreamTagSplitter(start_in_think, parse_tools)
    thinks, texts, calls = [], [], []
    for kind, val in (*s.feed(raw), *s.flush()):
        if kind == "thinking":
            thinks.append(val)
        elif kind == "text":
            texts.append(val)
        elif kind == "tool_call":
            calls.append({"id": _uid(id_prefix), "name": val["name"], "arguments": val.get("arguments", {})})
    visible = "".join(texts)
    return "".join(thinks).strip(), (visible.strip() if calls else visible), calls


def _stream_events(
    engine: InferenceEngine, prompt_ids: list[int], max_new: int, req: _SamplingReq,
    stop_ids: set[int], stops: list[str], splitter: _StreamTagSplitter | None = None,
) -> Iterator[tuple[str, Any]]:
    # Stream engine tokens with stop-string clipping and optional incremental tag splitting.
    emitted, final = "", {"finish_reason": "length", "prompt_tokens": len(prompt_ids), "completion_tokens": 0}
    for ev in engine.stream_generate(
        prompt_ids=prompt_ids, max_new_tokens=max_new, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, stop_ids=stop_ids
    ):
        if ev["finished"]:
            final = ev
            break
        if not (delta := ev["text"]):
            continue
        clipped, hit = _clip_stops(emitted + delta, stops) if stops else (emitted + delta, False)
        delta, emitted = clipped[len(emitted) :], clipped
        if delta:
            yield from (splitter.feed(delta) if splitter else [("text", delta)])
        if hit:
            final = {**final, "finish_reason": "stop", "hit_stop": True, "completion_tokens": final.get("completion_tokens", 0) + 1}
            break
    if splitter:
        yield from splitter.flush()
    yield "done", final


def create_app(engine: InferenceEngine, model_name: str = "mini-llm") -> FastAPI:
    app = FastAPI(title="Transformer Inference Server")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    created_ts = int(time.time())
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    ui_html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8").replace("__MODEL_NAME__", html.escape(model_name, quote=True))

    _chat_ids = lambda msgs, think: engine.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=think)[0]
    _stop_ids = lambda: {engine.tokenizer.eos_id, engine.tokenizer.end_id}
    _usage = lambda pt, ct: {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    _anth_stop = lambda has_tool, hit, raw: "tool_use" if has_tool else ("stop_sequence" if hit else ("max_tokens" if raw == "length" else "end_turn"))

    def _gen(prompt_ids: list[int], max_new: int, req: _SamplingReq, stop_ids: set[int], stops: list[str]) -> tuple[dict[str, Any], str, bool]:
        res = engine.generate(
            prompt_ids=prompt_ids, max_new_tokens=max_new, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, stop_ids=stop_ids
        )
        text, hit = _clip_stops(res["text"], stops) if stops else (res["text"], False)
        return res, text, hit

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(ui_html)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": model_name, "precision": engine.precision, "speculative": engine.use_speculative}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": created_ts, "owned_by": "mini-llm"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        prompt_ids = _chat_ids(_openai_to_chatml(req.messages, req.tools), req.enable_thinking)
        stops, max_new = _stops(req.stop), req.max_completion_tokens or req.max_tokens or 512
        req_id, ts, resp_model = _uid("chatcmpl-"), int(time.time()), req.model or model_name

        def _chunk(delta: dict[str, Any], finish: str | None = None, usage: dict[str, int] | None = None) -> str:
            body: dict[str, Any] = {"id": req_id, "object": "chat.completion.chunk", "created": ts, "model": resp_model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return _sse({**body, "usage": usage} if usage is not None else body)

        if req.stream:
            def _stream() -> Iterator[str]:
                yield _chunk({"role": "assistant"})
                tool_idx, final = 0, {}
                for kind, data in _stream_events(engine, prompt_ids, max_new, req, _stop_ids(), stops, _StreamTagSplitter(req.enable_thinking, bool(req.tools))):
                    if kind == "thinking":
                        yield _chunk({"reasoning_content": data})
                    elif kind == "text":
                        yield _chunk({"content": data})
                    elif kind == "tool_call":
                        yield _chunk({"tool_calls": [{"index": tool_idx, "id": _uid("call_"), "type": "function", "function": {"name": data["name"], "arguments": json.dumps(data.get("arguments", {}))}}]})
                        tool_idx += 1
                    else:
                        final = data
                usage = _usage(final.get("prompt_tokens", len(prompt_ids)), final.get("completion_tokens", 0)) if isinstance(req.stream_options, dict) and req.stream_options.get("include_usage") else None
                yield _chunk({}, finish="tool_calls" if tool_idx else final.get("finish_reason", "length"), usage=usage)
                yield "data: [DONE]\n\n"
            return StreamingResponse(_stream(), media_type="text/event-stream")

        res, text, hit = _gen(prompt_ids, max_new, req, _stop_ids(), stops)
        thinking, visible, tcs = _split_output(text, req.enable_thinking, bool(req.tools))
        msg: dict[str, Any] = {"role": "assistant", "content": visible if visible or not tcs else None}
        if thinking:
            msg["reasoning_content"] = thinking
        if tcs:
            msg["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}} for tc in tcs]
        return {
            "id": req_id, "object": "chat.completion", "created": ts, "model": resp_model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tcs else ("stop" if hit else res["finish_reason"])}],
            "usage": _usage(res["prompt_tokens"], res["completion_tokens"]),
            "stats": {"tokens_per_second": res["tokens_per_second"], "acceptance_rate": res["acceptance_rate"]},
        }

    @app.post("/v1/messages/count_tokens")
    def anthropic_count_tokens(req: AnthropicCountTokensRequest) -> dict[str, int]:
        think = isinstance(req.thinking, dict) and req.thinking.get("type") in ("enabled", "adaptive")
        return {"input_tokens": len(_chat_ids(_anthropic_to_chatml(req.messages, req.system, req.tools), think))}

    @app.post("/v1/messages")
    def anthropic_messages(req: AnthropicMessagesRequest):
        think = isinstance(req.thinking, dict) and req.thinking.get("type") in ("enabled", "adaptive")
        prompt_ids = _chat_ids(_anthropic_to_chatml(req.messages, req.system, req.tools), think)
        stops, msg_id, resp_model = _stops(req.stop_sequences), _uid("msg_", 16), req.model or model_name

        if req.stream:
            def _stream() -> Iterator[str]:
                yield _ev("message_start", message={"id": msg_id, "type": "message", "role": "assistant", "model": resp_model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0}})
                blk_idx, open_type, saw_tool, final = -1, None, False, {}

                def _close() -> Iterator[str]:
                    nonlocal open_type
                    if open_type is not None:
                        yield _ev("content_block_stop", index=blk_idx)
                        open_type = None

                for kind, data in _stream_events(engine, prompt_ids, req.max_tokens, req, _stop_ids(), stops, _StreamTagSplitter(think, bool(req.tools))):
                    if kind in ("thinking", "text"):
                        if open_type != kind:
                            yield from _close()
                            blk_idx, open_type = blk_idx + 1, kind
                            yield _ev("content_block_start", index=blk_idx, content_block={"type": kind, kind: ""})
                        yield _ev("content_block_delta", index=blk_idx, delta={"type": f"{kind}_delta", kind: data})
                    elif kind == "tool_call":
                        yield from _close()
                        blk_idx, saw_tool = blk_idx + 1, True
                        yield _ev("content_block_start", index=blk_idx, content_block={"type": "tool_use", "id": _uid("toolu_", 14), "name": data["name"], "input": {}})
                        yield _ev("content_block_delta", index=blk_idx, delta={"type": "input_json_delta", "partial_json": json.dumps(data.get("arguments", {}))})
                        yield _ev("content_block_stop", index=blk_idx)
                    else:
                        final = data
                yield from _close()
                yield _ev("message_delta", delta={"stop_reason": _anth_stop(saw_tool, final.get("hit_stop"), final.get("finish_reason")), "stop_sequence": None}, usage={"output_tokens": final.get("completion_tokens", 0)})
                yield _ev("message_stop")
            return StreamingResponse(_stream(), media_type="text/event-stream")

        res, text, hit = _gen(prompt_ids, req.max_tokens, req, _stop_ids(), stops)
        thinking, visible, tcs = _split_output(text, think, bool(req.tools), id_prefix="toolu_")
        blocks = ([{"type": "thinking", "thinking": thinking}] if thinking else []) + ([{"type": "text", "text": visible}] if (visible or not tcs) else [])
        blocks.extend({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]} for tc in tcs)
        return {"id": msg_id, "type": "message", "role": "assistant", "model": resp_model, "content": blocks, "stop_reason": _anth_stop(bool(tcs), hit, res["finish_reason"]), "stop_sequence": None, "usage": {"input_tokens": res["prompt_tokens"], "output_tokens": res["completion_tokens"]}}

    @app.post("/v1/responses")
    def openai_responses(req: ResponsesRequest):
        think = isinstance(req.reasoning, dict) and req.reasoning.get("effort") != "none"
        prompt_ids = _chat_ids(_responses_to_chatml(req.input, req.instructions, req.tools), think)
        max_new, resp_id, resp_model, ts = req.max_output_tokens or 1024, _uid("resp_", 16), req.model or model_name, int(time.time())
        _resp_obj = lambda status, out, text=None, pt=0, ct=0: {
            "id": resp_id, "object": "response", "created_at": ts, "status": status, "model": resp_model, "output": out,
            **({"output_text": text, "usage": {"input_tokens": pt, "output_tokens": ct, "total_tokens": pt + ct}} if text is not None else {}),
        }

        if req.stream:
            def _stream() -> Iterator[str]:
                base = _resp_obj("in_progress", [])
                yield _ev("response.created", response=base)
                yield _ev("response.in_progress", response=base)
                items, msg_id, msg_open, msg_idx, text_parts, think_parts, final = [], _uid("msg_"), False, -1, [], [], {}

                def _close_msg() -> Iterator[str]:
                    nonlocal msg_open
                    if not msg_open:
                        return
                    full = "".join(text_parts)
                    part = {"type": "output_text", "text": full, "annotations": []}
                    items[msg_idx], msg_open = {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [part]}, False
                    yield _ev("response.output_text.done", item_id=msg_id, output_index=msg_idx, content_index=0, text=full)
                    yield _ev("response.content_part.done", item_id=msg_id, output_index=msg_idx, content_index=0, part=part)
                    yield _ev("response.output_item.done", output_index=msg_idx, item=items[msg_idx])

                for kind, data in _stream_events(engine, prompt_ids, max_new, req, _stop_ids(), [], _StreamTagSplitter(think, bool(req.tools))):
                    if kind == "thinking":
                        think_parts.append(data)
                    elif kind == "text":
                        if not msg_open:
                            msg_open, msg_idx = True, len(items)
                            items.append({"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []})
                            yield _ev("response.output_item.added", output_index=msg_idx, item=items[msg_idx])
                            yield _ev("response.content_part.added", item_id=msg_id, output_index=msg_idx, content_index=0, part={"type": "output_text", "text": "", "annotations": []})
                        text_parts.append(data)
                        yield _ev("response.output_text.delta", item_id=msg_id, output_index=msg_idx, content_index=0, delta=data)
                    elif kind == "tool_call":
                        yield from _close_msg()
                        fc_idx, fc_id, args_json = len(items), _uid("fc_"), json.dumps(data.get("arguments", {}))
                        shell = {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": _uid("call_"), "name": data["name"], "arguments": ""}
                        items.append(shell)
                        yield _ev("response.output_item.added", output_index=fc_idx, item=shell)
                        yield _ev("response.function_call_arguments.delta", item_id=fc_id, output_index=fc_idx, delta=args_json)
                        yield _ev("response.function_call_arguments.done", item_id=fc_id, output_index=fc_idx, arguments=args_json)
                        items[fc_idx] = {**shell, "status": "completed", "arguments": args_json}
                        yield _ev("response.output_item.done", output_index=fc_idx, item=items[fc_idx])
                    else:
                        final = data
                yield from _close_msg()
                if think_parts:
                    # Prepend accumulated reasoning summary to match the Responses output order.
                    items.insert(0, {"id": _uid("rs_"), "type": "reasoning", "summary": [{"type": "summary_text", "text": "".join(think_parts).strip()}]})
                yield _ev("response.completed", response=_resp_obj("completed", items, "".join(text_parts), final.get("prompt_tokens", len(prompt_ids)), final.get("completion_tokens", 0)))
            return StreamingResponse(_stream(), media_type="text/event-stream")

        res, text, _ = _gen(prompt_ids, max_new, req, _stop_ids(), [])
        thinking, visible, tcs = _split_output(text, think, bool(req.tools))
        items = ([{"id": _uid("rs_"), "type": "reasoning", "summary": [{"type": "summary_text", "text": thinking}]}] if thinking else []) + ([{"id": _uid("msg_"), "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": visible, "annotations": []}]}] if (visible or not tcs) else [])
        items.extend({"id": _uid("fc_"), "type": "function_call", "status": "completed", "call_id": tc["id"], "name": tc["name"], "arguments": json.dumps(tc["arguments"])} for tc in tcs)
        return _resp_obj("completed", items, visible, res["prompt_tokens"], res["completion_tokens"])

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        prompt_ids, stop_ids, stops = engine.tokenizer.encode(req.prompt, add_bos=True), {engine.tokenizer.eos_id}, _stops(req.stop)
        req_id, ts, resp_model = _uid("cmpl-"), int(time.time()), req.model or model_name

        if req.stream:
            def _stream() -> Iterator[str]:
                finish = "length"
                for kind, data in _stream_events(engine, prompt_ids, req.max_tokens, req, stop_ids, stops):
                    if kind == "done":
                        finish = data.get("finish_reason", "length")
                    else:
                        yield _sse({"id": req_id, "object": "text_completion", "created": ts, "model": resp_model, "choices": [{"index": 0, "text": data, "finish_reason": None}]})
                yield _sse({"id": req_id, "object": "text_completion", "created": ts, "model": resp_model, "choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                yield "data: [DONE]\n\n"
            return StreamingResponse(_stream(), media_type="text/event-stream")

        res, text, hit = _gen(prompt_ids, req.max_tokens, req, stop_ids, stops)
        return {
            "id": req_id, "object": "text_completion", "created": ts, "model": resp_model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop" if hit else res["finish_reason"]}],
            "usage": _usage(res["prompt_tokens"], res["completion_tokens"]),
            "stats": {"tokens_per_second": res["tokens_per_second"], "acceptance_rate": res["acceptance_rate"]},
        }

    return app


def run_server(cfg: ServeConfig) -> None:
    engine = InferenceEngine.from_config(cfg)
    uvicorn.run(create_app(engine, model_name=cfg.model_name), host=cfg.host, port=cfg.port)

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""rknn_spark_server OpenAI 协议验收（标准库实现，可直接在板端跑）。

用法：
  python3 protocol_check.py --base http://127.0.0.1:8080 --slots off --save base.json
  python3 protocol_check.py --base http://127.0.0.1:8080 --slots on  --save slot.json
  python3 protocol_check.py --compare base.json slot.json

检查项：models 元数据、CORS 预检、chunked 请求体、流式 tool_calls 增量协议、
content=null、tool_choice=required、stop 句中截断、未知 response_format=400（含错误体形状）、
usage 尾块 choices=[]、/v1/responses（流式+非流式）、/v1/completions 流式、/v1/embeddings、思考分离
（reasoning_content 与 content 都不带思考标记）、Anthropic /v1/messages（非流式、
tool_use + tool_result 回放、流式事件顺序、thinking 块）、token 计数
（/v1/messages/count_tokens 与 /v1/chat/completions/input_tokens）、/props、
thinking_budget 的强制闭合、`chat_template_kwargs` 里的思考档位别名、多轮 KV 槽位续接。
"""
import argparse
import http.client
import json
import sys
import urllib.error
import urllib.request

TOOL_OPEN = "<tool" + "_call>"
TOOL_CLOSE = "</tool" + "_call>"
TAG_ARGK = "<arg" + "_key>"
TAG_ARGV = "<arg" + "_value>"
THINK_OPEN = "<think" + ">"
THINK_CLOSE = "</think" + ">"

PASS = []
FAIL = []


def ok(name, detail=""):
    PASS.append(name)
    print("PASS  %-38s %s" % (name, detail))


def bad(name, detail=""):
    FAIL.append(name)
    print("FAIL  %-38s %s" % (name, detail))


class Client(object):
    def __init__(self, base, key=None):
        if base.endswith("/"):
            base = base[:-1]
        self.base = base
        self.key = key
        if base.startswith("http://"):
            self.scheme, host = "http", base[len("http://"):]
        else:
            self.scheme, host = "https", base[len("https://"):]
        if "/" in host:
            host = host.split("/", 1)[0]
        self.host, self.port = (host.split(":", 1) + ["80"])[:2] if ":" in host else (host, "80" if self.scheme == "http" else "443")
        self.port = int(self.port)

    def _headers(self, extra=None):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        if extra:
            h.update(extra)
        return h

    def _conn(self, timeout):
        if self.scheme == "http":
            return http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)

    def post(self, path, body, timeout=600):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method="POST")
        for k, v in self._headers().items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def post_stream(self, path, body, timeout=900):
        """返回 (status, chunks)；chunks 是 data: 行解析后的 JSON（[DONE] -> None）。"""
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method="POST")
        for k, v in self._headers().items():
            req.add_header(k, v)
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            return e.code, []
        out = []
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                out.append(None)
                continue
            try:
                out.append(json.loads(payload))
            except ValueError:
                out.append({"_raw": payload})
        r.close()
        return 200, out

    def post_stream_events(self, path, body, timeout=900):
        """返回 (status, [(event_name, data_json), ...])；Anthropic 的 SSE 用 event: 区分类型。"""
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method="POST")
        for k, v in self._headers().items():
            req.add_header(k, v)
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            return e.code, []
        events = []
        pending = None
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("event:"):
                pending = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            try:
                obj = json.loads(payload)
            except ValueError:
                obj = {"_raw": payload}
            events.append((pending or obj.get("type"), obj))
            pending = None
        r.close()
        return 200, events

    def post_chunked(self, path, body, timeout=600):
        data = json.dumps(body).encode("utf-8")
        conn = self._conn(timeout)
        conn.putrequest("POST", path, skip_accept_encoding=True)
        for k, v in self._headers({"Transfer-Encoding": "chunked"}).items():
            conn.putheader(k, v)
        conn.endheaders()
        for i in range(0, len(data), 307):
            piece = data[i:i + 307]
            conn.send(("%x\r\n" % len(piece)).encode() + piece + b"\r\n")
        conn.send(b"0\r\n\r\n")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return resp.status, raw

    def options(self, path, timeout=30):
        req = urllib.request.Request(self.base + path, method="OPTIONS")
        req.add_header("Origin", "http://localhost")
        req.add_header("Access-Control-Request-Method", "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers)

    def get(self, path, timeout=60):
        req = urllib.request.Request(self.base + path, method="GET")
        for k, v in self._headers().items():
            if k != "Content-Type":
                req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")


def delta_texts(chunks, field):
    out = []
    for c in chunks:
        if not isinstance(c, dict):
            continue
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            if field in d and isinstance(d[field], str):
                out.append(d[field])
    return "".join(out)


def accumulate_tool_calls(chunks):
    calls = {}
    order = []
    bad_reason = None
    for c in chunks:
        if not isinstance(c, dict):
            continue
        for ch in c.get("choices") or []:
            for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                if "index" not in tc:
                    bad_reason = "tool_calls delta without index"
                    continue
                idx = tc["index"]
                if idx not in calls:
                    calls[idx] = {"id": None, "type": None, "name": None, "arguments": ""}
                    order.append(idx)
                cur = calls[idx]
                if tc.get("id"):
                    cur["id"] = tc["id"]
                if tc.get("type"):
                    cur["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    cur["arguments"] += fn["arguments"]
    return [calls[i] for i in order], bad_reason


def finish_reason(chunks):
    reason = None
    for c in chunks:
        if not isinstance(c, dict):
            continue
        for ch in c.get("choices") or []:
            if ch.get("finish_reason"):
                reason = ch["finish_reason"]
    return reason


def choices_empty_usage(chunks):
    for c in chunks:
        if isinstance(c, dict) and c.get("usage") and c.get("choices") == []:
            return c["usage"]
    return None


LONG_SYS = ("You are a careful assistant running on an embedded NPU. "
            "Follow the user's instructions exactly and keep answers short. ") * 48


def base_chat(thinking=False):
    return {
        "model": "Spark-X2.6-4B",
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {"thinking": thinking},
        "messages": [{"role": "system", "content": LONG_SYS}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="")
    ap.add_argument("--slots", choices=["on", "off"], default="off")
    ap.add_argument("--save", default="")
    ap.add_argument("--compare", nargs=2, default=None)
    args = ap.parse_args()

    if args.compare:
        a = json.load(open(args.compare[0]))
        b = json.load(open(args.compare[1]))
        same = a.get("turns") == b.get("turns")
        print("turns A: %r" % (a.get("turns"),))
        print("turns B: %r" % (b.get("turns"),))
        if same:
            ok("multi-turn byte-identical", "slot on/off outputs match")
        else:
            bad("multi-turn byte-identical", "slot on/off outputs differ")
        print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
        return 0 if not FAIL else 1

    c = Client(args.base, args.key or None)
    expect_slots = args.slots == "on"
    record = {"turns": [], "prefix": []}

    # 1) /v1/models 元数据
    st, body = c.get("/v1/models")
    try:
        m = json.loads(body)["data"][0]
        assert m.get("properties", {}).get("context_length", 0) > 0
        assert "tools" in m.get("supported_parameters", [])
        assert m.get("capabilities", {}).get("tools") is True
        ok("models metadata", "ctx=%s" % m["properties"]["context_length"])
    except Exception as e:
        bad("models metadata", "%s %s" % (st, e))

    # 2) CORS 预检
    st, hdrs = c.options("/v1/chat/completions")
    allow = hdrs.get("Access-Control-Allow-Methods", "") or hdrs.get("access-control-allow-methods", "")
    if st in (200, 204) and "POST" in allow.upper():
        ok("CORS preflight", allow)
    else:
        bad("CORS preflight", "%s %r" % (st, allow))

    # 3) chunked 请求体
    b = base_chat()
    b["messages"].append({"role": "user", "content": "Reply with the single word: pong"})
    st, body = c.post_chunked("/v1/chat/completions", b)
    if st == 200:
        ok("chunked request body", "200")
    else:
        bad("chunked request body", "%s %s" % (st, body[:200]))

    # 4) /v1/embeddings
    st, body = c.post("/v1/embeddings", {"input": ["hello", "world"]}, timeout=120)
    try:
        d = json.loads(body)
        assert len(d["data"]) == 2 and len(d["data"][0]["embedding"]) > 0
        ok("embeddings", "dim=%d" % len(d["data"][0]["embedding"]))
    except Exception as e:
        bad("embeddings", "%s %s" % (st, e))

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    tool_prompt = "Use the get_weather tool to look up Shanghai. You must call the tool, not answer in text."

    # 5) 流式 tool_calls 增量协议
    b = base_chat()
    b["messages"].append({"role": "user", "content": tool_prompt})
    b["tools"] = tools
    b["stream"] = True
    b["stream_options"] = {"include_usage": True}
    st, chunks = c.post_stream("/v1/chat/completions", b)
    calls, why = accumulate_tool_calls(chunks)
    content = delta_texts(chunks, "content")
    usage = choices_empty_usage(chunks)
    if st != 200:
        bad("stream tool_calls", "HTTP %s" % st)
    elif not chunks or chunks[-1] is not None:
        bad("stream tool_calls", "missing [DONE]")
    elif why:
        bad("stream tool_calls", why)
    elif not calls:
        bad("stream tool_calls", "no tool_calls in stream; content=%r" % content[:120])
    elif not calls[0]["id"] or calls[0]["type"] != "function" or not calls[0]["name"]:
        bad("stream tool_calls", "first delta missing id/type/name: %r" % (calls[0],))
    elif finish_reason(chunks) != "tool_calls":
        bad("stream tool_calls", "finish_reason=%r" % finish_reason(chunks))
    elif TOOL_OPEN in content or TOOL_CLOSE in content or TAG_ARGK in content or TAG_ARGV in content:
        bad("stream tool_calls", "raw tool markup leaked into content")
    elif usage is None:
        bad("stream tool_calls", "missing usage chunk with choices=[]")
    else:
        try:
            json.loads(calls[0]["arguments"] or "{}")
            ok("stream tool_calls", "id=%s name=%s args=%s" % (calls[0]["id"], calls[0]["name"],
                                                               (calls[0]["arguments"] or "")[:60]))
        except ValueError as e:
            bad("stream tool_calls", "arguments is not valid JSON: %s %r" % (e, calls[0]["arguments"][:120]))

    # 6) 非流式 content=null
    b = base_chat()
    b["messages"].append({"role": "user", "content": tool_prompt})
    b["tools"] = tools
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        msg = d["choices"][0]["message"]
        assert d["choices"][0]["finish_reason"] == "tool_calls"
        assert msg.get("content", "missing") is None
        assert len(msg.get("tool_calls") or []) >= 1
        ok("non-stream content=null", "tool_calls=%d" % len(msg["tool_calls"]))
    except Exception as e:
        bad("non-stream content=null", "%s %s" % (st, e))

    # 7) tool_choice=required
    b = base_chat()
    b["messages"].append({"role": "user", "content": "What time is it in Shanghai?"})
    b["tools"] = tools
    b["tool_choice"] = "required"
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        calls2 = d["choices"][0]["message"].get("tool_calls") or []
        assert d["choices"][0]["finish_reason"] == "tool_calls" and calls2
        assert calls2[0]["function"]["name"] == "get_weather"
        ok("tool_choice=required", "forced %s" % calls2[0]["function"]["name"])
    except Exception as e:
        bad("tool_choice=required", "%s %s" % (st, e))

    # 8) stop 句中截断
    b = base_chat()
    b["messages"].append({"role": "user", "content": "Reply with exactly this text and nothing else: abcdef"})
    b["stop"] = ["cd"]
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        text = d["choices"][0]["message"].get("content") or ""
        assert "cd" not in text, "stop string leaked: %r" % text
        ok("stop mid-sentence", "content=%r" % text[:40])
    except Exception as e:
        bad("stop mid-sentence", "%s %s" % (st, e))

    # 9) 未知 response_format -> 400
    b = base_chat()
    b["messages"].append({"role": "user", "content": "hi"})
    b["response_format"] = {"type": "yaml_mode"}
    st, body = c.post("/v1/chat/completions", b)
    if st != 400:
        bad("unknown response_format=400", "HTTP %s %s" % (st, body[:160]))
    else:
        try:
            e = json.loads(body)["error"]
            assert "message" in e and "type" in e and "param" in e, "error envelope keys=%r" % sorted(e)
            ok("unknown response_format=400", "error keys=%s" % ",".join(sorted(e)))
        except Exception as exc:
            bad("unknown response_format=400", "bad error envelope: %s %s" % (exc, body[:160]))

    # 10) /v1/responses 非流式
    st, body = c.post("/v1/responses", {
        "model": "Spark-X2.6-4B",
        "input": "Reply with the single word: pong",
        "max_output_tokens": 64,
        "temperature": 0,
        "reasoning": {"effort": "none"},
    })
    try:
        d = json.loads(body)
        assert d["object"] == "response" and d["status"] in ("completed", "incomplete")
        assert isinstance(d["output"], list) and d["output"]
        assert d["usage"]["input_tokens"] > 0
        ok("responses non-stream", "output items=%d" % len(d["output"]))
    except Exception as e:
        bad("responses non-stream", "%s %s" % (st, body[:200]))

    # 11) /v1/responses 流式
    st, chunks = c.post_stream("/v1/responses", {
        "model": "Spark-X2.6-4B",
        "input": "Reply with the single word: pong",
        "max_output_tokens": 64,
        "temperature": 0,
        "reasoning": {"effort": "none"},
        "stream": True,
    })
    types = [x.get("type") for x in chunks if isinstance(x, dict)]
    if st == 200 and "response.created" in types and "response.completed" in types:
        ok("responses stream", "events=%d" % len(types))
    else:
        bad("responses stream", "HTTP %s types=%r" % (st, types[:8]))

    # 12) 思考分离：reasoning_content 和 content 都要有，且都不能漏出思考标记
    b = base_chat(thinking=True)
    b["messages"].append({"role": "user", "content": "Explain TCP in one sentence."})
    b["max_tokens"] = 900
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        msg = d["choices"][0]["message"]
        r = msg.get("reasoning_content") or ""
        t = msg.get("content") or ""
        assert r, "no reasoning_content with thinking on"
        assert t, "content is empty: the thinking channel was never closed"
        for tag in (THINK_OPEN, THINK_CLOSE):
            assert tag not in r and tag not in t, "think tag leaked into a channel: %r" % tag
        ok("reasoning split", "reasoning=%d chars content=%d chars" % (len(r), len(t)))
    except Exception as e:
        bad("reasoning split", "%s %s" % (st, str(e)[:160]))

    # 13) Anthropic /v1/messages 非流式
    st, body = c.post("/v1/messages", {
        "model": "Spark-X2.6-4B",
        "max_tokens": 64,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "system": "You are a careful assistant. Answer briefly.",
        "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
    })
    try:
        d = json.loads(body)
        assert d.get("type") == "message" and d.get("role") == "assistant", "not a message object"
        kinds = [x.get("type") for x in (d.get("content") or [])]
        assert "text" in kinds, "no text block: %r" % (kinds,)
        assert d.get("stop_reason") in ("end_turn", "max_tokens", "stop_sequence"), d.get("stop_reason")
        assert d["usage"]["input_tokens"] > 0 and d["usage"]["output_tokens"] > 0
        ok("anthropic messages", "blocks=%r stop=%s" % (kinds, d["stop_reason"]))
    except Exception as e:
        bad("anthropic messages", "%s %s %s" % (st, e, body[:160]))

    # 14) Anthropic tool_use（tool_choice=any）+ tool_result 回放
    a_tools = [{
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }]
    st, body = c.post("/v1/messages", {
        "model": "Spark-X2.6-4B",
        "max_tokens": 256,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "tools": a_tools,
        "tool_choice": {"type": "any"},
        "messages": [{"role": "user", "content": "What is the weather in Shanghai right now?"}],
    })
    call_block = None
    try:
        d = json.loads(body)
        use = [x for x in (d.get("content") or []) if x.get("type") == "tool_use"]
        assert use, "no tool_use block: %r" % (d.get("content"),)
        call_block = use[0]
        assert call_block.get("name") == "get_weather", call_block.get("name")
        assert isinstance(call_block.get("input"), dict) and call_block["input"], "input is not an object"
        assert d.get("stop_reason") == "tool_use", d.get("stop_reason")
        ok("anthropic tool_use", "name=%s input=%r" % (call_block["name"], call_block["input"]))
    except Exception as e:
        bad("anthropic tool_use", "%s %s %s" % (st, e, body[:160]))

    if call_block:
        st, body = c.post("/v1/messages", {
            "model": "Spark-X2.6-4B",
            "max_tokens": 64,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "tools": a_tools,
            "messages": [
                {"role": "user", "content": "What is the weather in Shanghai right now?"},
                {"role": "assistant", "content": [call_block]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_block["id"],
                                              "content": "22C and clear"}]},
            ],
        })
        try:
            d = json.loads(body)
            texts = [x.get("text", "") for x in (d.get("content") or []) if x.get("type") == "text"]
            joined = " ".join(texts)
            assert "22" in joined or "clear" in joined.lower(), "tool result not used: %r" % joined[:120]
            ok("anthropic tool_result replay", "%r" % joined[:60])
        except Exception as e:
            bad("anthropic tool_result replay", "%s %s %s" % (st, e, body[:160]))
    else:
        bad("anthropic tool_result replay", "skipped: no tool_use block")

    # 15) Anthropic 流式：事件顺序 + 工具调用走 content_block(tool_use) / input_json_delta
    st, ev = c.post_stream_events("/v1/messages", {
        "model": "Spark-X2.6-4B",
        "max_tokens": 256,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "tools": a_tools,
        "tool_choice": {"type": "any"},
        "messages": [{"role": "user", "content": "What is the weather in Shanghai right now?"}],
        "stream": True,
    })
    names = [e for e, _ in ev]
    need = ["message_start", "content_block_start", "content_block_delta", "content_block_stop",
            "message_delta", "message_stop"]
    missing = [n for n in need if n not in names]
    blocks = [d.get("content_block", {}) for _, d in ev if d.get("type") == "content_block_start"]
    kinds = [b.get("type") for b in blocks]
    deltas = [d.get("delta", {}) for _, d in ev if d.get("type") == "content_block_delta"]
    mdelta = [d for _, d in ev if d.get("type") == "message_delta"]
    if st != 200:
        bad("anthropic stream", "HTTP %s" % st)
    elif missing:
        bad("anthropic stream", "missing events=%r got=%r" % (missing, names[:12]))
    elif names[0] != "message_start" or names[-1] != "message_stop":
        bad("anthropic stream", "first=%r last=%r" % (names[0], names[-1]))
    elif "tool_use" not in kinds:
        bad("anthropic stream", "no tool_use block started: %r" % (kinds,))
    elif "input_json_delta" not in [d.get("type") for d in deltas]:
        bad("anthropic stream", "no input_json_delta events")
    elif not mdelta or mdelta[0].get("delta", {}).get("stop_reason") != "tool_use":
        bad("anthropic stream", "message_delta=%r" % (mdelta[:1],))
    else:
        partial = "".join(d.get("partial_json", "") for d in deltas if d.get("type") == "input_json_delta")
        try:
            json.loads(partial or "{}")
            ok("anthropic stream", "events=%d blocks=%r args=%s" % (len(names), kinds, partial[:60]))
        except ValueError as e:
            bad("anthropic stream", "input_json_delta is not valid JSON: %s %r" % (e, partial[:80]))

    # 15b) Anthropic stop_sequences -> stop_reason=stop_sequence + stop_sequence 回显
    st, body = c.post("/v1/messages", {
        "model": "Spark-X2.6-4B", "max_tokens": 64, "temperature": 0,
        "thinking": {"type": "disabled"}, "stop_sequences": ["."],
        "messages": [{"role": "user", "content": "Say the words: one two three"}],
    })
    try:
        d = json.loads(body)
        assert d.get("stop_reason") == "stop_sequence", d.get("stop_reason")
        assert d.get("stop_sequence") == ".", d.get("stop_sequence")
        text = "".join(x.get("text", "") for x in (d.get("content") or []) if x.get("type") == "text")
        assert "." not in text, "stop sequence leaked: %r" % text[:60]
        ok("anthropic stop_sequences", "text=%r" % text[:40])
    except Exception as e:
        bad("anthropic stop_sequences", "%s %s %s" % (st, e, body[:160]))

    # 15c) Anthropic 错误体形状（不是 OpenAI 的 error 对象）
    st, body = c.post("/v1/messages", {"model": "Spark-X2.6-4B", "max_tokens": 16,
                                       "messages": [{"role": "wizard", "content": "hi"}]})
    try:
        d = json.loads(body)
        assert st == 400, "HTTP %s" % st
        assert d.get("type") == "error" and d["error"].get("type") == "invalid_request_error", d
        ok("anthropic error envelope", d["error"]["message"][:50])
    except Exception as e:
        bad("anthropic error envelope", "%s %s %s" % (st, e, body[:160]))

    # 16) Anthropic thinking 块：思考必须独立成块、排在正文之前，且两块都不漏出思考标记。
    #     模型有时会"只想不作答"（见 docs/server.md 4.3），那种情况允许没有 text 块。
    st, body = c.post("/v1/messages", {
        "model": "Spark-X2.6-4B",
        "max_tokens": 900,
        "temperature": 0,
        "thinking": {"type": "enabled", "budget_tokens": 512},
        "messages": [{"role": "user", "content": "Explain TCP in one sentence."}],
    })
    try:
        d = json.loads(body)
        blocks = d.get("content") or []
        kinds = [x.get("type") for x in blocks]
        assert "thinking" in kinds, "no thinking block: %r" % (kinds,)
        think = [x for x in blocks if x.get("type") == "thinking"][0]
        assert think.get("thinking"), "empty thinking block"
        assert "signature" in think, "thinking block has no signature field"
        assert d.get("stop_reason") in ("end_turn", "max_tokens", "tool_use"), d.get("stop_reason")
        if "text" in kinds:
            assert kinds.index("thinking") < kinds.index("text"), "thinking must come first: %r" % (kinds,)
        for blk in blocks:
            raw = (blk.get("thinking") or "") + (blk.get("text") or "")
            assert THINK_OPEN not in raw and THINK_CLOSE not in raw, "think tag leaked into a block"
        ok("anthropic thinking", "thinking=%d chars text=%s stop=%s"
           % (len(think["thinking"]), "text" in kinds, d.get("stop_reason")))
    except Exception as e:
        bad("anthropic thinking", "%s %s %s" % (st, e, body[:160]))

    # 17) token 计数：count_tokens / input_tokens 必须与真实 usage 一致（预算和计费都按这套数）
    count_msgs = [{"role": "user", "content": "Count these tokens carefully: the quick brown fox."}]
    probe_chat = {"model": "Spark-X2.6-4B", "max_tokens": 16, "temperature": 0,
                  "chat_template_kwargs": {"thinking": False}, "messages": count_msgs}
    probe_anth = {"model": "Spark-X2.6-4B", "max_tokens": 16, "temperature": 0,
                  "thinking": {"type": "disabled"}, "messages": count_msgs}
    st, body = c.post("/v1/messages/count_tokens", probe_anth)
    st2, body2 = c.post("/v1/chat/completions/input_tokens", probe_chat)
    try:
        a = json.loads(body)["input_tokens"]
        b2 = json.loads(body2)["input_tokens"]
        assert a > 0 and b2 > 0, "zero token count"
        ok("token counting endpoints", "anthropic=%d openai=%d" % (a, b2))
    except Exception as e:
        bad("token counting endpoints", "%s/%s %s %s" % (st, st2, e, (body + body2)[:160]))
        a = b2 = 0

    st, body = c.post("/v1/chat/completions", probe_chat)
    try:
        real = json.loads(body)["usage"]["prompt_tokens"]
        assert b2 == real, "input_tokens=%d but the request actually used %d" % (b2, real)
        ok("input_tokens == usage", "%d tokens" % real)
    except Exception as e:
        bad("input_tokens == usage", "%s %s" % (e, body[:160]))

    st, body = c.post("/v1/messages", probe_anth)
    try:
        u = json.loads(body)["usage"]
        real = u["input_tokens"] + u.get("cache_read_input_tokens", 0)
        assert a == real, "count_tokens=%d but the request actually used %d" % (a, real)
        ok("count_tokens == usage", "%d tokens" % real)
    except Exception as e:
        bad("count_tokens == usage", "%s %s" % (e, body[:160]))

    # 17b) 开思考的口径也要对得上（runtime 在两种模式下补的标记不同）
    probe_think = {"model": "Spark-X2.6-4B", "max_tokens": 16, "temperature": 0,
                   "chat_template_kwargs": {"thinking": True}, "messages": count_msgs}
    st, body = c.post("/v1/chat/completions/input_tokens", probe_think)
    try:
        est_t = json.loads(body)["input_tokens"]
        st2, body2 = c.post("/v1/chat/completions", probe_think)
        d2 = json.loads(body2)
        real_t = d2["usage"]["prompt_tokens"]
        assert est_t == real_t, "thinking on: estimate=%d actual=%d" % (est_t, real_t)
        ok("thinking-on token count", "%d tokens" % real_t)
    except Exception as e:
        bad("thinking-on token count", "%s %s" % (e, (body + body2)[:200]))

    # 18) /props 运行时参数
    st, body = c.get("/props")
    try:
        d = json.loads(body)
        assert d.get("model_alias"), "missing model_alias"
        assert d.get("n_ctx", 0) > 0, "missing n_ctx"
        assert d.get("default_generation_settings", {}).get("params"), "missing default_generation_settings"
        tg = d.get("thinking_guard") or {}
        assert "force_answer_close" in tg, "missing thinking_guard"
        assert tg.get("close_token_id", -1) >= 0, "thinking close token not in vocab: %r" % (tg,)
        ok("props", "n_ctx=%s slots=%s close_token=%s" % (d["n_ctx"], d.get("total_slots"), tg["close_token_id"]))
    except Exception as e:
        bad("props", "%s %s %s" % (st, e, body[:160]))

    # 19) /v1/completions 流式：必须是 text_completion 的 SSE 分片，不是整包 JSON
    st, chunks = c.post_stream("/v1/completions", {
        "model": "Spark-X2.6-4B", "prompt": "Once upon a time", "max_tokens": 24, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    })
    got_text, objs, fin, usage = "", set(), None, None
    for ch in chunks:
        if not isinstance(ch, dict):
            continue
        objs.add(ch.get("object"))
        for pick in ch.get("choices") or []:
            got_text += pick.get("text") or ""
            if pick.get("finish_reason"):
                fin = pick["finish_reason"]
        if ch.get("usage"):
            usage = ch["usage"]
    if st != 200:
        bad("completions stream", "HTTP %s" % st)
    elif "text_completion" not in objs:
        bad("completions stream", "chunks are not text_completion: %r" % sorted(map(str, objs)))
    elif not got_text.strip():
        bad("completions stream", "no text deltas")
    elif fin not in ("stop", "length"):
        bad("completions stream", "finish_reason=%r" % fin)
    elif usage is None or usage.get("completion_tokens", 0) <= 0:
        bad("completions stream", "missing usage tail: %r" % usage)
    else:
        ok("completions stream", "chars=%d finish=%s completion_tokens=%s"
           % (len(got_text), fin, usage.get("completion_tokens")))

    # 20) 多轮 KV 槽位续接（同时记录输出用于 on/off 对拍）
    #     每一轮都顺带核对 usage.prompt_tokens == /v1/chat/completions/input_tokens：
    #     槽位续接之后"这段会话到底缓存了多少 token"只有服务端知道，第三轮起最容易算错
    #     （早期版本把 runtime 单次报告的 n_total_tokens 当成了 KV 真实长度）。
    turns = []
    prefix = []
    msgs = [{"role": "system", "content": LONG_SYS}, {"role": "user", "content": "My name is Ada. Remember it. Answer with OK only."}]
    for i, user_text in enumerate(["What is my name? Answer with the name only.", "Repeat the name once more."]):
        b = base_chat()
        b["messages"] = msgs
        b["max_tokens"] = 96
        st, body = c.post("/v1/chat/completions", b)
        try:
            d = json.loads(body)
            ans = d["choices"][0]["message"].get("content") or ""
            u = d.get("usage") or {}
            prefix.append(u.get("kv_prefix_tokens", 0))
            turns.append(ans)
            stc, bodyc = c.post("/v1/chat/completions/input_tokens", b)
            want = json.loads(bodyc).get("input_tokens") if stc == 200 else None
            got = u.get("prompt_tokens")
            if isinstance(want, int) and want != got:
                bad("multi-turn token accounting turn %d" % (i + 1), "usage.prompt_tokens=%r but input_tokens=%d"
                    % (got, want))
            msgs = msgs + [{"role": "assistant", "content": ans}, {"role": "user", "content": user_text}]
        except Exception as e:
            bad("multi-turn slot turn %d" % (i + 1), "%s %s" % (st, e))
            turns.append("")
            prefix.append(0)
    if all(turns):
        ok("multi-turn output", "turns=%r" % (turns,))
    else:
        bad("multi-turn output", "empty turn: %r" % (turns,))
    if expect_slots:
        if len(prefix) > 1 and prefix[-1] > 0:
            ok("KV slot reuse", "kv_prefix_tokens=%r" % (prefix,))
        else:
            bad("KV slot reuse", "expected second turn to reuse KV, prefix=%r" % (prefix,))
    else:
        if all(p == 0 for p in prefix):
            ok("KV slot off baseline", "prefix=%r" % (prefix,))
        else:
            bad("KV slot off baseline", "prefix should be 0, got %r" % (prefix,))

    # 21) thinking_budget：思考段到量就闭合，并且仍能给出正文
    b = base_chat(thinking=True)
    b["messages"].append({"role": "user", "content": "用一句话说明什么是幂等性。"})
    b["max_tokens"] = 900
    b["thinking_budget"] = 64
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        msg = d["choices"][0]["message"]
        u = d.get("usage") or {}
        assert "thinking_tokens" in u, "usage has no thinking_tokens"
        assert u["thinking_tokens"] <= 64, "thinking ran past the budget: %s" % u["thinking_tokens"]
        t = msg.get("content") or ""
        assert t, "empty content even with a thinking budget"
        assert THINK_CLOSE not in t and THINK_OPEN not in t, "think tag leaked into content"
        ok("thinking_budget cap", "thinking_tokens=%s forced=%s content=%d chars"
           % (u["thinking_tokens"], u.get("forced_answer_close", 0), len(t)))
    except Exception as e:
        bad("thinking_budget cap", "%s %s" % (st, str(e)[:160]))

    # 22) chat_template_kwargs 里的档位别名：reasoning_effort / thinking_effort 必须真的关掉思考
    b = base_chat(thinking=True)
    b["messages"].append({"role": "user", "content": "Reply with the single word: pong"})
    b["max_tokens"] = 64
    b["chat_template_kwargs"] = {"reasoning_effort": "none"}
    st, body = c.post("/v1/chat/completions", b)
    try:
        d = json.loads(body)
        msg = d["choices"][0]["message"]
        assert not (msg.get("reasoning_content") or ""), "thinking still on with reasoning_effort=none"
        assert "pong" in (msg.get("content") or "").lower(), "no answer: %r" % (msg.get("content"),)
        ok("effort alias in chat_template_kwargs", "thinking turned off as asked")
    except Exception as e:
        bad("effort alias in chat_template_kwargs", "%s %s" % (st, str(e)[:160]))

    record["turns"] = turns
    record["prefix"] = prefix
    if args.save:
        with open(args.save, "w") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print("saved -> %s" % args.save)

    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    if FAIL:
        print("failed: " + ", ".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())

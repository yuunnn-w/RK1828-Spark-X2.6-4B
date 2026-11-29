#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""Agent 场景端到端检查：思考开着 + 流式 + 多轮工具调用（DeepSeek Harness 的用法）。

用法：python3 agent_check.py --base http://127.0.0.1:8080
"""
import argparse
import json
import sys
import urllib.request

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "city name"}},
            "required": ["city"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the workspace",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "file path"}},
            "required": ["path"],
        },
    },
}]


def post(base, path, body, stream=False):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    r = urllib.request.urlopen(req, timeout=900)
    if not stream:
        return json.loads(r.read().decode("utf-8", "replace"))
    chunks = []
    for raw in r:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunks.append(json.loads(payload))
    return chunks


def collect(chunks):
    text = ""
    reasoning = ""
    calls = {}
    finish = None
    usage = None
    for c in chunks:
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            d = ch.get("delta") or {}
            text += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                slot["args"] += fn.get("arguments") or ""
    return text, reasoning, [calls[k] for k in sorted(calls)], finish, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    args = ap.parse_args()
    fails = []

    msgs = [{"role": "system", "content": "You are a coding agent. Use tools when they help; never invent results."},
            {"role": "user", "content": "What is the weather in Shanghai right now?"}]
    body = {"model": "Spark-X2.6-4B", "messages": msgs, "tools": TOOLS, "stream": True,
            "max_tokens": 700, "temperature": 0,
            "chat_template_kwargs": {"thinking": args.thinking == "on"}}
    text, reasoning, calls, finish, usage = collect(post(args.base, "/v1/chat/completions", body, stream=True))
    print("turn1 finish=%r calls=%r content=%r reasoning=%d chars" % (finish, [c["name"] for c in calls], text[:60], len(reasoning)))
    if not calls:
        fails.append("turn1: no tool_calls (thinking=%s)" % args.thinking)
    elif calls[0]["name"] != "get_weather":
        fails.append("turn1: wrong tool %r" % calls[0]["name"])
    else:
        try:
            args_obj = json.loads(calls[0]["args"] or "{}")
            assert "Shanghai" in json.dumps(args_obj), args_obj
            print("turn1 args ok: %r" % (args_obj,))
        except Exception as e:
            fails.append("turn1: bad arguments JSON: %s %r" % (e, calls[0]["args"]))

    if calls:
        msgs2 = msgs + [
            {"role": "assistant", "content": text, "reasoning_content": reasoning,
             "tool_calls": [{"id": c["id"], "type": "function",
                             "function": {"name": c["name"], "arguments": c["args"]}} for c in calls]},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "22C and clear"},
            {"role": "user", "content": "Summarize the tool result in one short sentence."},
        ]
        body2 = dict(body)
        body2["messages"] = msgs2
        text2, reasoning2, calls2, finish2, usage2 = collect(post(args.base, "/v1/chat/completions", body2, stream=True))
        print("turn2 finish=%r content=%r usage=%r" % (finish2, text2[:120], (usage2 or {}).get("prompt_tokens_details")))
        if "22" not in text2 and "clear" not in text2.lower():
            fails.append("turn2: answer does not use the tool result: %r" % text2[:120])
        if usage2 and (usage2.get("prompt_tokens_details") or {}).get("cached_tokens", 0) <= 0:
            print("note: turn2 did not reuse KV (expected when --kv-slots is off)")

    print("\n%s" % ("AGENT CHECK OK" if not fails else "AGENT CHECK FAILED:\n  " + "\n  ".join(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

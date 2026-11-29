#!/usr/bin/env python3
# token 计数口径的一致性探针：估算端点必须等于真实 usage.prompt_tokens。
# 用法: python3 tools/token_count_check.py [--base http://127.0.0.1:8080]
import argparse
import json
import sys
import urllib.request

_ap = argparse.ArgumentParser()
_ap.add_argument("--base", default="http://127.0.0.1:8080")
BASE = _ap.parse_args().base
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                          "parameters": {"type": "object",
                                                        "properties": {"city": {"type": "string"}}}}}]
LONGSYS = ("You are a careful assistant on an embedded NPU. Follow instructions exactly. " * 40)

CASES = [
    ("plain", {"messages": [{"role": "user", "content": "Explain TCP in one sentence."}]}, False, False),
    ("long-system", {"messages": [{"role": "system", "content": LONGSYS},
                                  {"role": "user", "content": "hi"}]}, False, False),
    ("two-turn", {"messages": [{"role": "user", "content": "first question about numbers"},
                               {"role": "assistant", "content": "answer one"},
                               {"role": "user", "content": "second question"}]}, False, False),
    ("tools", {"messages": [{"role": "user", "content": "weather in Shanghai?"}], "tools": TOOLS}, True, False),
    ("think-on", {"messages": [{"role": "user", "content": "What is 17*23?"}]}, False, True),
    ("tools+think", {"messages": [{"role": "user", "content": "weather in Beijing?"}], "tools": TOOLS}, True, True),
    ("cjk", {"messages": [{"role": "user", "content": "请用一句话解释什么是幂等性，并给出中文例子。"*3}]}, False, False),
]


def post(path, body, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


bad = 0
for name, extra, has_tools, think_on in CASES:
    body = {"model": "Spark-X2.6-4B", "max_tokens": 8, "temperature": 0}
    body.update(extra)
    body["chat_template_kwargs"] = {"thinking": think_on}
    est = post("/v1/chat/completions/input_tokens", body)["input_tokens"]
    d = post("/v1/chat/completions", body)      # 估算在前、真实在后：两者必须相同（不靠预热兜底）
    real = d["usage"]["prompt_tokens"]
    slot = " kv_slot=%s" % d["usage"].get("kv_slot") if "kv_slot" in d["usage"] else ""
    mark = "OK " if est == real else "BAD"
    if est != real:
        bad += 1
    print("%s %-12s estimate=%-5d actual=%-5d diff=%+d%s" % (mark, name, est, real, est - real, slot))

props = json.loads(urllib.request.urlopen(BASE + "/props", timeout=30).read().decode())
print("\nprompt_accounting:", json.dumps(props.get("prompt_accounting"), indent=1))
sys.exit(1 if bad else 0)

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""思考开着时的 KV 槽位续接检查。

服务端把 assistant 历史重建成 "思考开标记 + reasoning_content + 思考闭标记 + content"，
只有这段文本与上一轮卡上的原始生成文本逐字相同，第二轮才能接着已有 KV 往下算。
这里用一条足够长的 system 越过 --kv-slot-min-tokens 门槛，然后比较：
  1) 第二轮是否命中槽位（usage.kv_prefix_tokens > 0）；
  2) 命中槽位的第二轮与"客户端不带 reasoning 的冷启动"两种路径下，回答是否一致。

用法：python3 slot_think_check.py [--base http://127.0.0.1:8080]
"""
import argparse
import json
import sys
import urllib.request

LONG = ("You are a careful assistant running on an embedded NPU. "
        "Follow the user's instructions exactly and keep answers short. ") * 60


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def chat(base, msgs, max_tokens=200):
    return post(base, {"model": "Spark-X2.6-4B", "messages": msgs, "temperature": 0,
                       "max_tokens": max_tokens, "stream": False})


def msg_of(d):
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    u = d.get("usage") or {}
    return m.get("content") or "", m.get("reasoning_content") or "", ch.get("finish_reason"), \
        u.get("kv_prefix_tokens", 0), u.get("prompt_tokens", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    fails = []

    # 第一轮：带长 system + 一条短问题，开思考
    msgs = [{"role": "system", "content": LONG},
            {"role": "user", "content": "My name is Ada. Remember it. Reply with OK only."}]
    c1, r1, f1, p1, pt1 = msg_of(chat(args.base, msgs))
    print("turn1 finish=%r content=%r reasoning=%d chars prefix=%d prompt=%d" % (f1, c1[:40], len(r1), p1, pt1))
    if not r1:
        fails.append("turn1 produced no reasoning_content (thinking is on by default)")

    # 第二轮：原样回放 content + reasoning_content
    msgs2 = msgs + [{"role": "assistant", "content": c1, "reasoning_content": r1},
                    {"role": "user", "content": "What is my name? Answer with the name only."}]
    c2, r2, f2, p2, pt2 = msg_of(chat(args.base, msgs2))
    print("turn2 finish=%r content=%r reasoning=%d chars prefix=%d prompt=%d" % (f2, c2[:40], len(r2), p2, pt2))
    if p2 <= 0:
        fails.append("turn2 did not reuse KV (kv_prefix_tokens=%r): the replayed thinking text "
                     "does not match what was generated on the card" % p2)
    if "ada" not in (c2 + r2).lower():
        fails.append("turn2 lost the context: %r" % c2[:80])

    # 对照：同样的两轮，但第一轮不回放 reasoning -> 应当退回冷启动，结果仍要正确
    msgs3 = msgs + [{"role": "assistant", "content": c1},
                    {"role": "user", "content": "What is my name? Answer with the name only."}]
    c3, r3, f3, p3, pt3 = msg_of(chat(args.base, msgs3))
    print("turn2-noreasoning finish=%r content=%r prefix=%d" % (f3, c3[:40], p3))
    if "ada" not in (c3 + r3).lower():
        fails.append("cold-start turn without reasoning lost the context: %r" % c3[:80])

    print("\n%s" % ("SLOT+THINKING OK" if not fails else "SLOT+THINKING FAILED:\n  " + "\n  ".join(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

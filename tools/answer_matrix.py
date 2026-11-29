#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""answer_matrix.py — 开放性任务上"交不出正文"的发生率。

默认走客户端真实路径（思考分离）：统计 message.content 有没有正文，并读 usage 里的
thinking_tokens / forced_answer_close 判断这段正文是不是服务端兜底出来的。
加 --raw 走 reasoning_format=none：content 就是模型的原始解码文本，脚本自己按最后一个思考结束
标记切出答案段——用来区分"模型根本没写答案段"和"服务端把答案段切掉了"，也用来确认兜底没有改动
模型本来正常收尾的那些请求。

  python3 tools/answer_matrix.py [--base URL] [--runs N] [--raw] [--min-answer-rate 1.0]

退出码 0 = 每个"思考开"的场景都拿到了正文。
"""
import argparse
import json
import sys
import time
import urllib.request

THINK_CLOSE = "<" + "/think>"
PERSONA = (
    "你是「小满」，一个常驻B站的虚拟主播，21岁，深夜电台档《小满不打烊》的主持人。\n"
    "说话风格：短句，口语，带一点损人的幽默，偶尔自嘲，绝不端着。\n"
    "习惯：喜欢用'欸''啊这''得了吧'这类语气词；被夸会岔开话题；被杠不会生气，会用玩笑化解。\n"
    "边界：不聊政治，不剧透正在播的番，不说教，不写长段。\n"
    "输出契约：要说话就只写发出去的那一句，不写分析、不写『比如』、不写备选句。\n"
    "你现在在一个粉丝群里闲聊，群里的都是看过你直播的老观众。"
)
USER = "群里有人说‘虚拟主播不就是电子宠物吗’，你打算怎么回？直接给一句你要发出去的原话。"

# (说明, thinking, temperature, thinking_effort_inject, top_k, thinking_budget)
GRID = [
    ("think-on server-default temp", True, None, None, None, None),
    ("think-on temp0.6", True, 0.6, None, None, None),
    ("think-on temp0", True, 0.0, None, None, None),
    ("think-on temp0.6 no-effort-inject", True, 0.6, False, None, None),
    ("think-on temp1.0 top_k20", True, None, None, 20, None),
    ("think-on temp1.0 budget300", True, None, None, None, 300),
    ("think-off temp0.4", False, 0.4, None, None, None),
]


def call(base, raw, thinking, temperature, inject, top_k, budget, max_tokens):
    body = {
        "model": "Spark-X2.6-4B",
        "stream": False,
        "max_tokens": max_tokens,
        "thinking": thinking,
        "messages": [{"role": "system", "content": PERSONA}, {"role": "user", "content": USER}],
    }
    if raw:
        body["reasoning_format"] = "none"
    if temperature is not None:
        body["temperature"] = temperature
    if top_k is not None:
        body["top_k"] = top_k
    if budget is not None:
        body["thinking_budget"] = budget
    if inject is not None:
        body["chat_template_kwargs"] = {"thinking_effort_inject": inject}
    t0 = time.time()
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode("utf-8"))
    ch, u = r["choices"][0], r.get("usage", {})
    content = ch["message"].get("content") or ""
    reasoning = ch["message"].get("reasoning_content") or ""
    p = content.rfind(THINK_CLOSE)
    if raw and thinking:
        # 原始文本里没有结束标记 = 模型这一轮根本没进答案段
        answer = content[p + len(THINK_CLOSE):] if p >= 0 else ""
    elif raw:
        answer = content  # 关思考时整段本来就是答案通道
    else:
        answer = content
    return {
        "elapsed": round(time.time() - t0, 1),
        "finish": ch.get("finish_reason"),
        "completion": u.get("completion_tokens"),
        "guard": bool(u.get("degeneration_guard")),
        "forced": bool(u.get("forced_answer_close")),
        "think_tokens": u.get("thinking_tokens", 0),
        "close_marker": p >= 0,
        "answer_chars": len(answer.strip()),
        "reasoning_chars": len(reasoning),
        "answer_tail": answer.strip()[-60:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://192.168.0.121:8080")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--raw", action="store_true", help="不拆通道，看模型原始文本")
    ap.add_argument("--min-answer-rate", type=float, default=1.0, help="思考开的场景至少要有多高比例拿到正文")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rows = []
    think_n = think_ok = 0
    for label, thinking, temp, inject, top_k, budget in GRID:
        for i in range(a.runs):
            try:
                r = call(a.base, a.raw, thinking, temp, inject, top_k, budget, a.max_tokens)
            except Exception as exc:  # noqa: BLE001
                r = {"error": repr(exc), "answer_chars": 0, "finish": "-", "completion": None,
                     "close_marker": False, "guard": False, "forced": False, "think_tokens": 0,
                     "reasoning_chars": 0, "answer_tail": "", "elapsed": 0}
            r["case"] = label
            r["thinking"] = thinking
            rows.append(r)
            if thinking:
                think_n += 1
                if r["answer_chars"] > 0:
                    think_ok += 1
            sys.stdout.write("%-34s run%d %.0fs finish=%-6s comp=%-5s answer=%-5s reasoning=%-5s "
                             "guard=%-5s forced=%-5s thinktok=%s\n" % (
                                 label, i, r["elapsed"], r["finish"], r["completion"], r["answer_chars"],
                                 r["reasoning_chars"], r["guard"], r["forced"], r["think_tokens"]))
            sys.stdout.flush()
            if r["answer_tail"]:
                sys.stdout.write("    tail: " + json.dumps(r["answer_tail"], ensure_ascii=True) + "\n")
                sys.stdout.flush()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    rate = think_ok / float(think_n) if think_n else 0.0
    sys.stdout.write("SUMMARY thinking-on got an answer %d/%d (rate %.2f, required %.2f)\n"
                     % (think_ok, think_n, rate, a.min_answer_rate))
    return 0 if rate >= a.min_answer_rate else 1


if __name__ == "__main__":
    sys.exit(main())

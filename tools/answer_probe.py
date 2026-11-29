#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
# answer_probe.py — 原始解码文本探针：把服务端未切分的模型输出（含模板标记）打出来。
#
# 用途：判断"正文为空"到底是模型真的没写答案段，还是服务端把答案段切掉了。
# reasoning_format=none 让服务端不做通道切分，content 就是模型的原始文本流。
#
#   python3 tools/answer_probe.py [--base URL] [--thinking on|off] [--temperature T]
#                                 [--max-tokens N] [--effort E] [--no-effort-inject]
import argparse
import json
import sys
import time
import urllib.request

DEFAULT_PERSONA = (
    "你是「小满」，一个常驻B站的虚拟主播，21岁，深夜电台档《小满不打烊》的主持人。\n"
    "说话风格：短句，口语，带一点损人的幽默，偶尔自嘲，绝不端着。\n"
    "习惯：喜欢用'欸''啊这''得了吧'这类语气词；被夸会岔开话题；被杠不会生气，会用玩笑化解。\n"
    "边界：不聊政治，不剧透正在播的番，不说教，不写长段。\n"
    "输出契约：要说话就只写发出去的那一句，不写分析、不写『比如』、不写备选句。\n"
    "你现在在一个粉丝群里闲聊，群里的都是看过你直播的老观众。"
)

DEFAULT_USER = "群里有人说‘虚拟主播不就是电子宠物吗’，你打算怎么回？直接给一句你要发出去的原话。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://192.168.0.121:8080")
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--no-effort-inject", action="store_true")
    ap.add_argument("--split", action="store_true", help="用 deepseek 切分（默认不切分，看原始文本）")
    ap.add_argument("--persona-file", default=None)
    ap.add_argument("--user", default=DEFAULT_USER)
    a = ap.parse_args()

    persona = DEFAULT_PERSONA
    if a.persona_file:
        with open(a.persona_file, encoding="utf-8") as f:
            persona = f.read()

    body = {
        "model": "Spark-X2.6-4B",
        "stream": False,
        "max_tokens": a.max_tokens,
        "reasoning_format": "deepseek" if a.split else "none",
        "messages": [{"role": "system", "content": persona}, {"role": "user", "content": a.user}],
    }
    if a.thinking == "on":
        body["thinking"] = True
    else:
        body["thinking"] = False
    if a.temperature is not None:
        body["temperature"] = a.temperature
    if a.effort is not None:
        # 服务端认的是 reasoning_effort（顶层或 chat_template_kwargs）；thinking_effort 是官方模板里那个
        # 变量的名字，作为别名同样接受。参数必须真的落到 prompt 上，否则探针结论是假的。
        body["reasoning_effort"] = a.effort
    if a.no_effort_inject:
        body["chat_template_kwargs"] = {"thinking_effort_inject": False}

    t0 = time.time()
    req = urllib.request.Request(
        a.base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode("utf-8"))
    dt = time.time() - t0
    ch = r["choices"][0]
    m = ch["message"]
    u = r.get("usage", {})
    text = m.get("content")
    if text is None:
        text = m.get("reasoning_content") or ""
    print("elapsed %.1fs finish=%s prompt=%s completion=%s guard=%s" % (
        dt, ch.get("finish_reason"), u.get("prompt_tokens"), u.get("completion_tokens"),
        u.get("degeneration_guard", 0)))
    print("--- raw (%d chars) ---" % len(text))
    sys.stdout.write(repr(text))
    print()
    print("--- tail repr ---")
    sys.stdout.write(repr(text[-160:]))
    print()


if __name__ == "__main__":
    main()

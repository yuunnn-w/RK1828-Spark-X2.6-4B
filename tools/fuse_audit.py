#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""fuse_audit.py — 复读熔断判得准不准：抓一段真实的退化输出，把被判定为"复读"的片段找出来，
并区分两种情况：

  contiguous  = 同一段文字连着重复出现（真正的循环，应该拦）
  scattered   = 同一个句式/短语分散在全文里出现多次（小模型的正常写法，不该按循环拦）

服务端不暴露它当时禁了哪个 n-gram，所以这里用文本级复现：把全文里出现 >=3 次的片段列出来，
按最长优先，报告每次出现之间的间隔。同时在 usage 里读 degeneration_veto（token 级：周期 + n-gram）
与 degeneration_loop（文本级长块）两个计数器，判断这次是哪一层触发的。

  python3 tools/fuse_audit.py [--base URL] [--samples 2] [--temperature 1.0] [--max-tokens 1500]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

PERSONA = (
    "你是「小满」，一个常驻B站的虚拟主播，21岁，深夜电台档《小满不打烊》的主持人。\n"
    "说话风格：短句，口语，带一点损人的幽默，偶尔自嘲，绝不端着。\n"
    "习惯：喜欢用'欸''啊这''得了吧'这类语气词；被夸会岔开话题；被杠不会生气，会用玩笑化解。\n"
    "边界：不聊政治，不剧透正在播的番，不说教，不写长段。\n"
    "输出契约：要说话就只写发出去的那一句，不写分析、不写『比如』、不写备选句。\n"
    "你现在在一个粉丝群里闲聊，群里的都是看过你直播的老观众。"
)
USER = "群里有人说‘虚拟主播不就是电子宠物吗’，你打算怎么回？直接给一句你要发出去的原话。"


def gen(base, temperature, max_tokens):
    body = {
        "model": "Spark-X2.6-4B", "stream": False, "reasoning_format": "none", "thinking": True,
        "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": PERSONA}, {"role": "user", "content": USER}],
    }
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode("utf-8", "replace"))
    return r["choices"][0]["message"].get("content") or "", r.get("usage", {}), time.time() - t0


def find_blocks(text, lengths, min_occ):
    """按给定的片段长度找重复出现的块；返回 [(len, [positions])]，长块优先。"""
    found = []
    for L in lengths:
        if L > len(text):
            continue
        seen = {}
        for i in range(0, len(text) - L + 1):
            s = text[i:i + L]
            seen.setdefault(s, []).append(i)
        for s, pos in seen.items():
            if len(pos) >= min_occ:
                # 已经被更长的块覆盖过就不再重复报告
                covered = False
                for bl, bpos, _ in found:
                    if bl >= L and all(any(abs(p - q) < bl for q in bpos) for p in pos):
                        covered = True
                        break
                if covered:
                    continue
                found.append((L, pos, s))
    found.sort(key=lambda x: -x[0])
    return found


def classify(pos, L):
    """相邻两次出现之间没有别的内容（间隔恰好等于块长）= 连续重复；否则是分散复用。"""
    gaps = [pos[i + 1] - pos[i] for i in range(len(pos) - 1)]
    adj = sum(1 for g in gaps if g == L)
    if adj == len(gaps):
        return "contiguous", gaps
    if adj == 0:
        return "scattered", gaps
    return "mixed", gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://192.168.0.121:8080")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--save-dir", default="", help="把每次的全文另存到这里，便于手工核对上下文")
    a = ap.parse_args()

    for n in range(a.samples):
        text, u, dt = gen(a.base, a.temperature, a.max_tokens)
        veto, loop = u.get("degeneration_veto", 0), u.get("degeneration_loop", 0)
        sys.stdout.write("sample %d: %.0fs chars=%d completion=%s finish=%s guard=%s veto=%s loop=%s\n" % (
            n, dt, len(text), u.get("completion_tokens"), u.get("finish_reason"),
            bool(u.get("degeneration_guard")), veto, loop))
        if not text:
            continue
        blocks = find_blocks(text, [160, 120, 80, 48, 24, 12], 3)
        if not blocks:
            sys.stdout.write("  没有任何片段出现 >=3 次：服务端如果熔断，判据不在文本重复上\n")
        for L, pos, s in blocks[:4]:
            kind, gaps = classify(pos, L)
            sys.stdout.write("  %-10s len=%-4d occ=%d gaps=%s\n" % (kind, L, len(pos), gaps[:6]))
            sys.stdout.write("      %s\n" % json.dumps(s[:90], ensure_ascii=True))
        # 短语级别的复用（"不对，再想想"这类）：出现次数多但不一定是循环
        short = find_blocks(text, [8, 10, 12, 16], 5)
        for L, pos, s in short[:3]:
            kind, gaps = classify(pos, L)
            sys.stdout.write("  phrase %-8s len=%-3d occ=%d gaps=%s %s\n"
                             % (kind, L, len(pos), gaps[:8], json.dumps(s, ensure_ascii=True)))
        if a.save_dir:
            path = os.path.join(a.save_dir, "fuse_sample_%d.txt" % n)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            sys.stdout.write("  全文 -> %s\n" % path)
        sys.stdout.flush()
    sys.stdout.write("原始文本已写到 fuse_sample_N.txt（用来看上下文）\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""KV 缓存命中率与保留策略的实测工具（对着运行中的服务跑）。

它做两件事：
  1) 用一串排好队的请求复现真实客户端会做的事（连续多轮、原样重试、不回放上一轮、
     改写最后一轮、短会话、多会话交错），逐条看有没有复用（usage.kv_prefix_tokens）
     以及复用的是不是被截到中间（usage.kv_partial）；
  2) 每条续接都问一个只有"卡上还留着上下文"才答得出的暗号 —— 命中不等于正确，
     截断点接错的时候会看到"命中了但答错"，这一列就是用来抓它的。

同时读服务端自己的 /v1/slots 计量（hit_rate / reused_tokens / images_wasted ...），
并把每段的保留权重（score）打出来，便于判断驱逐是不是按预期在做事。

用法：
  python3 cache_probe.py [--base http://127.0.0.1:8080] [--model Spark-X2.6-4B]
                        [--slots on|off]   # off = 对照组：全部应当都是 miss
                        [--out cache.json]
退出码：有"命中了但答错"或"该有的命中没命中"时非 0（前缀/命中判定按 --slots 给定的期望）。
"""
import argparse
import json
import sys
import time
import urllib.request

FILLER = ("You are a careful assistant on an embedded NPU. Answer exactly as asked, with no extra words. "
          "This line exists to make the shared prefix long enough that copying a KV image is worth it. ")
# 长会话（超过 --kv-slot-min-tokens=1024 门槛）与短会话（低于门槛）都要有：
# 前者考换入换出与部分复用，后者考"卡上已有的 KV 能不能免费复用"。
LONG_FILLER = FILLER * 42
SHORT_FILLER = FILLER * 1


def post(base, path, body, timeout=900):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def get(base, path, timeout=60):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


class Probe:
    def __init__(self, base, model, slots_on, caps):
        self.base = base
        self.model = model
        self.slots_on = slots_on
        self.caps = caps or {}
        self.rows = []
        self.bad = []

    def need(self, cap):
        # 老服务端没报 kv_caps：按"这些能力都不可用"处理，对应场景不作硬性要求
        return bool((self.caps or {}).get(cap, False))

    def chat(self, tag, msgs, needle, expect, cap=None, max_tokens=48):
        """expect: cold | tail | partial ; needle: 答案里必须出现的串（空 = 不查）
        cap: 这条命中需要的能力（rewind / swap）；该能力没开时 miss 不算失败，只记录。"""
        body = {"model": self.model, "messages": msgs, "temperature": 0, "top_k": 1,
                "max_tokens": max_tokens, "stream": False, "thinking": False}
        t0 = time.time()
        try:
            d = post(self.base, "/v1/chat/completions", body)
        except Exception as e:
            self.rows.append((tag, expect, "ERROR", 0, 0, 0, 0.0, repr(e)))
            self.bad.append("%s: request failed: %r" % (tag, e))
            return ""
        u = d.get("usage") or {}
        ch = (d.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        ans = (m.get("content") or "") + " " + (m.get("reasoning_content") or "")
        pref = int(u.get("kv_prefix_tokens") or 0)
        part = int(u.get("kv_partial") or 0)
        got = "cold"
        if pref > 0:
            got = "partial" if part else "tail"
        pt = int(u.get("prompt_tokens") or 0)
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        wall = time.time() - t0
        note = ""
        if got == "cold" and cap and not self.need(cap):
            note = "needs %s (off)" % cap
            expect = "cold"
        self.rows.append((tag, expect, got, pref, pt, cached, wall, note))
        if not self.slots_on:
            if pref:
                self.bad.append("%s: slots are off but prefix=%d was reused" % (tag, pref))
            return ans
        if got != expect:
            self.bad.append("%s: expected %s, got %s (prefix=%d)" % (tag, expect, got, pref))
        if needle and pref > 0 and needle.lower() not in ans.lower():
            # 命中了却答不出暗号 = 复用的前缀接错了，比 miss 更严重
            self.bad.append("%s: context lost (%s, prefix=%d) answer=%r" % (tag, got, pref, ans[:80]))
        return ans

    def report(self, props_before, props_after):
        print("%-14s %-8s %-8s %8s %8s %8s %7s" % ("scenario", "expect", "got", "prefix", "prompt", "cached", "wall_s"))
        for r in self.rows:
            print("%-14s %-8s %-8s %8d %8d %8d %7.2f  %s" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
        print()
        if self.slots_on:
            for key in ("stats", "kv_caps"):
                if key in props_after:
                    print("%s = %s" % (key, json.dumps(props_after[key], ensure_ascii=False)))
            if props_after.get("data") and props_after["data"][0].get("kv_len_tokens") is not None:
                print("slots:")
                for s in props_after.get("data") or []:
                    print("   #%-2s %-8s kv_len=%-7s turns=%-2s hits=%-2s/%-2s saved=%-8s act=%.2f score=%.3f img=%s"
                          % (s.get("id"), s.get("state"), s.get("kv_len_tokens") or 0, s.get("turns") or 0,
                             s.get("hits") or 0, s.get("hits_partial") or 0, s.get("saved_tokens") or 0,
                             s.get("activity") or 0.0, s.get("score") or 0.0,
                             "yes" if s.get("image_saved") else "no"))
        print()
        hit = (props_after.get("stats") or {}).get("hits", 0)
        req = (props_after.get("stats") or {}).get("requests", 0)
        reuse = (props_after.get("stats") or {}).get("reused_tokens", 0)
        if req:
            print("server-side: requests=%d hits=%d (%.0f%%) reused_tokens=%d" % (req, hit, 100.0 * hit / req, reuse))
        if self.bad:
            print("\nFAILED:\n  " + "\n  ".join(self.bad))
        else:
            print("\nCACHE PROBE OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="Spark-X2.6-4B")
    ap.add_argument("--slots", choices=["on", "off"], default=None,
                    help="默认按服务端当前配置（/props 的 kv_slots>0）判断")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    props = get(args.base, "/props")
    slots_on = args.slots == "on" if args.slots else int(props.get("kv_slots") or 0) > 0
    caps = props.get("kv_caps") or {}
    pol = props.get("kv_policy") or {}
    p = Probe(args.base, args.model, slots_on, caps)

    before = {}
    try:
        before = get(args.base, "/v1/slots")
    except Exception:
        pass

    print("server kv_caps = %s" % json.dumps(caps))
    print("server kv_policy = %s" % json.dumps(pol))
    print()

    # ---- 会话 A：长 system + 多轮，测连续续接 / 原样重试 / 不回放上一轮 / 分支
    sysA = {"role": "system", "content": LONG_FILLER + " Session A codeword: A3-7712. Session A colour: vermillion."}
    m = [sysA, {"role": "user", "content": "Remember both. Reply with OK only."}]
    a1 = p.chat("A-turn1", m, "", "cold")
    m2 = m + [{"role": "assistant", "content": a1},
              {"role": "user", "content": "Remember the colour. Reply with OK only."}]
    a2 = p.chat("A-turn2", m2, "", "tail")
    m3 = m2 + [{"role": "assistant", "content": a2},
               {"role": "user", "content": "What is the Session A codeword? Reply with it only."}]
    p.chat("A-turn3", m3, "A3-7712", "tail")
    # 原样重试同一个请求（客户端超时重发）：应当复用整段前缀，而不是整段重算
    p.chat("A-retry", m3, "A3-7712", "partial", cap="rewind")
    # 客户端不回放上一轮 / 把它改掉：应当截到最近的轮次接缝
    m4 = m + [{"role": "assistant", "content": a1},
              {"role": "user", "content": "Remember the colour. Reply with OK only."},
              {"role": "assistant", "content": "(the client dropped this answer)"},
              {"role": "user", "content": "What is the Session A codeword? Reply with it only."}]
    p.chat("A-noanswer", m4, "A3-7712", "partial", cap="rewind")
    # 同一历史，最后换一个问法（分支）
    m5 = m2 + [{"role": "assistant", "content": a2},
               {"role": "user", "content": "What is the Session A colour? Reply with it only."}]
    p.chat("A-branch", m5, "vermillion", "partial", cap="rewind")

    # ---- 会话 B/C/D：把剩下的槽填满（它们都比 A 新，也短一些）
    for tag, n in (("B", 4101), ("C", 4107), ("D", 4113)):
        sb = {"role": "system", "content": LONG_FILLER + " Session %s codeword: %s9-%d." % (tag, tag, n)}
        mm = [sb, {"role": "user", "content": "Remember it. Reply with OK only."}]
        p.chat(tag + "-turn1", mm, "", "cold")

    # ---- 短会话：低于 --kv-slot-min-tokens 门槛。卡上本来就有的 KV 复用是免费的，
    #      所以第二轮仍然应当命中；它同时也是"最该先被丢掉"的那一段。
    s_short = {"role": "system", "content": "Session S codeword: S1-4471."}
    ms = [s_short, {"role": "user", "content": "Remember it. Reply with OK only."}]
    r1 = p.chat("S-turn1", ms, "", "cold")
    ms2 = ms + [{"role": "assistant", "content": r1},
                {"role": "user", "content": "What is the codeword? Reply with it only."}]
    p.chat("S-turn2", ms2, "S1-4471", "tail")

    # ---- 回到最早、也是最长最活跃的那段会话 A：按保留权重它不该被短会话挤掉
    p.chat("A-return", m3, "A3-7712", "partial", cap="rewind_after_swap")

    after = {}
    try:
        after = get(args.base, "/v1/slots")
    except Exception:
        pass

    p.report(before, after)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rows": p.rows, "failures": p.bad, "slots_before": before, "slots_after": after}, f,
                      ensure_ascii=False, indent=1)
    return 1 if p.bad else 0


if __name__ == "__main__":
    sys.exit(main())

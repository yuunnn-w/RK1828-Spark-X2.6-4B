#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
"""gguf_token_id.py — 查 tokenizer.gguf 里某个字符串是不是单个 token，以及它的 id。

  python3 tools/gguf_token_id.py <tokenizer.gguf> "</think>" "<think>" ...

同时打印 control/special 标记，用来判断被强制写入的 token 会不会被 runtime 当成停止符。
"""
import struct
import sys

TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    n = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(n))[0]


def rd_str(f):
    ln = rd(f, "Q")
    return f.read(ln).decode("utf-8", "replace")


def main():
    path = sys.argv[1]
    want = sys.argv[2:]
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not GGUF"
        version = rd(f, "I")
        n_tensors = rd(f, "Q")
        n_kv = rd(f, "Q")
        meta = {}
        for _ in range(n_kv):
            key = rd_str(f)
            t = rd(f, "I")
            if t == 8:
                val = rd_str(f)
            elif t == 9:
                et = rd(f, "I")
                cnt = rd(f, "Q")
                if et == 8:
                    val = [rd_str(f) for _ in range(cnt)]
                elif et in TYPES:
                    val = [rd(f, TYPES[et]) for _ in range(cnt)]
                else:
                    raise SystemExit("array element type %d not handled" % et)
            elif t in TYPES:
                val = rd(f, TYPES[t])
            else:
                raise SystemExit("type %d not handled" % t)
            meta[key] = val
    tokens = meta.get("tokenizer.ggml.tokens") or []
    print("gguf v%d tensors=%d kv=%d tokens=%d" % (version, n_tensors, n_kv, len(tokens)))
    for k in ("tokenizer.ggml.token_type", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.bos_token_id",
              "tokenizer.ggml.padding_token_id", "tokenizer.ggml.added_tokens"):
        if k in meta:
            v = meta[k]
            print("%s = %s" % (k, v if not isinstance(v, list) or len(v) < 40 else str(v[:40]) + "…"))
    for w in want:
        ids = [i for i, s in enumerate(tokens) if s == w]
        print("exact %r -> ids %s" % (w, ids))
        for i in ids:
            tt = None
            if isinstance(meta.get("tokenizer.ggml.token_type"), list) and i < len(meta["tokenizer.ggml.token_type"]):
                tt = meta["tokenizer.ggml.token_type"][i]
            print("   id %d token_type=%s" % (i, tt))
        sub = [(i, s) for i, s in enumerate(tokens) if w in s and i not in ids]
        print("   contains-match: %s" % (sub[:10],))


if __name__ == "__main__":
    main()

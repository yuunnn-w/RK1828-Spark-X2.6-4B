#!/bin/sh
# SPDX-FileCopyrightText: 2026 yuunnn-w
# SPDX-License-Identifier: GPL-3.0-only
# 打一份能直接跑的 aarch64 发布包（二进制 + README + sha256），给 GitHub Release 用。
#
# 必须在卡端主机上跑：二进制要是在目标架构上编译出来的，交叉编译出来的那份没验过。
#   sh scripts/make_release_asset.sh 1.2.2
# 可选参数：build 目录（默认 build）、输出目录（默认当前目录）。
#
# 产出：<out>/rknn_spark_server_aarch64_v<ver>.tar.gz 和同名 .sha256。
set -e

VER=${1:?"usage: make_release_asset.sh <version> [build_dir] [out_dir]"}
BUILD=${2:-build}
OUT=${3:-.}
BIN="$BUILD/rknn_spark_server"
NAME="rknn_spark_server_aarch64_v$VER"

if [ ! -x "$BIN" ]; then
  echo "找不到可执行文件 $BIN；先在板端 cd build && make -j4" >&2
  exit 1
fi
mkdir -p "$OUT"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp "$BIN" "$STAGE/rknn_spark_server"

cat > "$STAGE/README.txt" <<EOF
rknn_spark_server $VER — RK1828 上的 Spark-X2.6 OpenAI / Anthropic 推理服务（aarch64）

这一份只是可执行文件。它要跑在已经装好 RKNN3 运行时与卡端驱动的机器上：
librknn3_api、rknn3_transfer_proxy 与卡固件必须同版本（本版按 1.2.0 验证），
并且能读到模型四件套（.rknn / .weight / .tokenizer.gguf / .embed.bin）。

跑法（参数顺序是固定的，先看 --help）：
  ./rknn_spark_server <model.rknn> <model.weight> <core_mask> <tokenizer.gguf> <embed.bin> <ctx> [safetensors] --host 0.0.0.0 --port 8080
  ./rknn_spark_server --help

模型与部署配置见仓库的 docs/build.md 与 docs/server.md；用 systemd 常驻服务照
deploy/install_service.sh 装。

源码：https://github.com/yuunnn-w/RK1828-Spark-X2.6-4B （GPL-3.0，第三方部件见 NOTICE）
EOF

tar czf "$OUT/$NAME.tar.gz" -C "$STAGE" rknn_spark_server README.txt
cd "$OUT"
sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256"
ls -l "$NAME.tar.gz" "$NAME.tar.gz.sha256"
cat "$NAME.tar.gz.sha256"
md5 "$NAME.tar.gz" 2>/dev/null || md5sum "$NAME.tar.gz"

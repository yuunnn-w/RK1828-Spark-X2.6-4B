#!/bin/sh
# 一次性实验：把 RKNN3 的 SAVE_CHECKPOINT KV 策略开起来，看"截到中间再继续"这条路径能不能通。
# 只在维护窗口跑：先停掉 rknn3-llm.service，用另一个端口起一份临时实例。
# 用法：sh /root/sparkserver2/scripts/probe_ckpt.sh [interval] [count]
. /etc/rknn3-llm.env
BIN=${BIN:-/root/sparkserver2/build/rknn_spark_server}
MODEL_DIR=${MODEL_DIR:-/root/models/Spark-X2.6-120}
INTERVAL=${1:-1024}
COUNT=${2:-4}

exec env TMPDIR=/run/rknn3 "$BIN" \
    "$MODEL_DIR/$MODEL_NAME.rknn" \
    "$MODEL_DIR/$MODEL_NAME.weight" \
    "$CORE_MASK" \
    "$MODEL_DIR/$BASE_NAME.tokenizer.gguf" \
    "$MODEL_DIR/$BASE_NAME.embed.bin" \
    "$CTX" \
    "$MODEL_DIR/$MODEL_NAME.safetensors" \
    --host 127.0.0.1 \
    --port 8099 \
    --kv-slots 4 \
    --kv-slot-dir /run/rk1828-kv \
    --kvcache-policy 256 \
    --kv-ckpt-start 0 \
    --kv-ckpt-interval "$INTERVAL" \
    --kv-ckpt-count "$COUNT" \
    --reasoning-format deepseek

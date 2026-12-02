#!/bin/sh
# 启动包装：读环境变量配置文件（默认 /etc/rk1828-spark.env）里可选的覆盖项，然后 exec 服务进程。
# 这样改参数不必动 systemd 单元；systemd 只负责常驻与重启。
PREFIX=${RK1828_SPARK_PREFIX:-${PREFIX:-/opt/rk1828-spark}}
CONF=${RK1828_SPARK_CONF:-/etc/rk1828-spark.env}
if [ -f "$CONF" ]; then
    # shellcheck disable=SC1090
    . "$CONF"
fi

# KV 槽位镜像目录：配置了 KV_SLOT_TMPFS_SIZE 时，若目录还不是 tmpfs 就挂一个（纯内存，掉电即失）
if [ -n "${KV_SLOT_DIR:-}" ] && [ -n "${KV_SLOT_TMPFS_SIZE:-}" ]; then
    mkdir -p "$KV_SLOT_DIR"
    if ! mountpoint -q "$KV_SLOT_DIR"; then
        mount -t tmpfs -o "size=$KV_SLOT_TMPFS_SIZE,mode=0755" tmpfs "$KV_SLOT_DIR" ||             echo "warn: mount tmpfs on $KV_SLOT_DIR failed; KV images will live on disk" >&2
    fi
fi

BIN=${BIN:-$PREFIX/bin/rknn_spark_server}
MODEL_DIR=${MODEL_DIR:-$PREFIX/model}
MODEL_NAME=${MODEL_NAME:-Spark-X2.6-4B-73728-kvi4}
BASE_NAME=${BASE_NAME:-Spark-X2.6-4B}
CORE_MASK=${CORE_MASK:-0xff}
CTX=${CTX:-73728}

# 若把 librknn3_api.so / librknn3_api_rkcp.so 放在 $PREFIX/lib 而不是系统目录，这里会生效
if [ -d "$PREFIX/lib" ]; then
    LD_LIBRARY_PATH="$PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi

exec env TMPDIR="${TMPDIR:-/run/rknn3}" "$BIN" \
    "$MODEL_DIR/$MODEL_NAME.rknn" \
    "$MODEL_DIR/$MODEL_NAME.weight" \
    "$CORE_MASK" \
    "$MODEL_DIR/$BASE_NAME.tokenizer.gguf" \
    "$MODEL_DIR/$BASE_NAME.embed.bin" \
    "$CTX" \
    "$MODEL_DIR/$MODEL_NAME.safetensors" \
    --host "${HOST:-0.0.0.0}" \
    --port "${PORT:-8080}" \
    --model-alias "${ALIAS:-Spark-X2.6-4B}" \
    --thinking "${THINKING:-on}" \
    --temp "${TEMP:-1.0}" \
    --top-k "${TOP_K:-0}" \
    --top-p "${TOP_P:-0.95}" \
    --repeat-penalty "${REPEAT_PENALTY:-1.0}" \
    --frequency-penalty "${FREQ_PENALTY:-0.0}" \
    --presence-penalty "${PRESENCE_PENALTY:-0.0}" \
    --max-new-tokens "${MAX_NEW:-0}" \
    --max-new-tokens-cap "${MAX_NEW_CAP:-0}" \
    --request-timeout-sec "${REQ_TIMEOUT:-1200}" \
    --max-connections "${MAX_CONNS:-128}" \
    --max-queue "${MAX_QUEUE:-64}" \
    --thinking-effort-inject "${EFFORT_INJECT:-on}" \
    --kv-slots "${KV_SLOTS:-0}" \
    --kv-slot-dir "${KV_SLOT_DIR:-/run/rk1828-kv}" \
    --kv-slot-min-tokens "${KV_SLOT_MIN_TOKENS:-1024}"     --kv-slot-max-image-mb "${KV_SLOT_MAX_IMAGE_MB:-2560}"     --kv-slot-max-total-mb "${KV_SLOT_MAX_TOTAL_MB:-10240}" \
    --kv-slot-rewind "${KV_SLOT_REWIND:-auto}" \
    --kv-slot-swap "${KV_SLOT_SWAP:-auto}" \
    --kv-slot-activity-tau "${KV_SLOT_ACTIVITY_TAU:-1800}" \
    --kv-slot-len-weight "${KV_SLOT_LEN_WEIGHT:-1.0}" \
    --kv-slot-keep-floor "${KV_SLOT_KEEP_FLOOR:-0.25}" \
    --kv-slot-sim-floor "${KV_SLOT_SIM_FLOOR:-0.10}" \
    --stream-tools "${STREAM_TOOLS:-on}" \
    --tool-grammar "${TOOL_GRAMMAR:-on}" \
    --embeddings "${EMBEDDINGS:-on}" \
    ${EFFORT:+--reasoning-effort "$EFFORT"} \
    ${API_KEY:+--api-key "$API_KEY"} \
    ${EXTRA_ARGS:-}

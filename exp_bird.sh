#!/usr/bin/env bash
set -euo pipefail

# 参数初始化
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# export MODEL_NAME="${MODEL_NAME:-Qwen3.5-9B}"
export MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
MODEL_TAG="${MODEL_NAME//\//_}"

# OpenAI客户端请求参数；max_tokens包含思考与最终输出。
# SQL 生成默认 1.0，其他阶段默认 0.6。分阶段环境变量优先于全局 TEMPERATURE。
export EXPLORE_TEMPERATURE="${EXPLORE_TEMPERATURE:-${TEMPERATURE:-0.6}}"
export GENERATE_TEMPERATURE="${GENERATE_TEMPERATURE:-${TEMPERATURE:-1.0}}"
export REVISE_TEMPERATURE="${REVISE_TEMPERATURE:-${TEMPERATURE:-0.6}}"
export SELECT_TEMPERATURE="${SELECT_TEMPERATURE:-${TEMPERATURE:-0.6}}"
TEMP_TAG="temp${EXPLORE_TEMPERATURE}"
if [[ "$EXPLORE_TEMPERATURE" != "$GENERATE_TEMPERATURE" || "$EXPLORE_TEMPERATURE" != "$REVISE_TEMPERATURE" || "$EXPLORE_TEMPERATURE" != "$SELECT_TEMPERATURE" ]]; then
    TEMP_TAG="temp_explore${EXPLORE_TEMPERATURE}_generate${GENERATE_TEMPERATURE}_revise${REVISE_TEMPERATURE}_select${SELECT_TEMPERATURE}"
fi

export DATASET="bird"
# export SPLIT="${SPLIT:-dev}"
export SPLIT="${SPLIT:-minidev}"
# 按 AutoLink 论文附录 C 的 BIRD 设置，初始检索默认召回 30 列。
export TOP_N="${TOP_N:-30}"

# 默认在实验进程内用 CPU 编码。显式设置服务地址时沿用外部嵌入接口。
export EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-}"
export EMBEDDING_API_KEY="${EMBEDDING_API_KEY:-EMPTY}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-bge-m3}"
export EMBEDDING_MODEL_PATH="${EMBEDDING_MODEL_PATH:-/root/autodl-tmp/models/bge-m3}"
export EMBEDDING_DIMENSIONS="${EMBEDDING_DIMENSIONS:-0}"
export EMBEDDING_MAX_TOKENS="${EMBEDDING_MAX_TOKENS:-8192}"
EMBEDDING_TAG=""
if [[ -z "$EMBEDDING_BASE_URL" ]]; then EMBEDDING_TAG="_cpu"; fi
RUN_ID="${RUN_ID:-run01}"
export AUTOLINK_RUN_ID="$RUN_ID"
export RUN_TAG="${RUN_TAG:-main_${TEMP_TAG}_top${TOP_N}${EMBEDDING_TAG}_${RUN_ID}}"

USER_ARGS=()
while (($#)); do
    case "$1" in
        --split) SPLIT="${2:?--split requires a value}"; shift 2 ;;
        --split=*) SPLIT="${1#--split=}"; shift ;;
        --output_dir) OUTPUT_DIR="${2:?--output_dir requires a value}"; shift 2 ;;
        --output_dir=*) OUTPUT_DIR="${1#--output_dir=}"; shift ;;
        *) USER_ARGS+=("$1"); shift ;;
    esac
done
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/autolink_${DATASET}_${SPLIT}_${MODEL_TAG}_${RUN_TAG}}"

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export MAX_TOKENS="${MAX_TOKENS:-16384}"
# 模型请求超时（秒）；覆盖探索、SQL生成、修订和选择阶段。
export MODEL_TIMEOUT="${MODEL_TIMEOUT:-1800}"

export DATA_ROOT="${DATA_ROOT:-../datasets/bird}"
# 同一阶段并发处理的题目数；设为1恢复串行。
WORKERS="${WORKERS:-16}"
# 探索和修订阶段的 SQLite 读取上限。批量候选执行仍由 WORKERS 控制。
export SQL_READERS="${SQL_READERS:-8}"

echo "$RUN_ID -> $OUTPUT_DIR" >&2
exec python "$REPO_DIR/run_experiment.py" \
    --dataset "$DATASET" --split "$SPLIT" --workers "$WORKERS" \
    --data_root "$DATA_ROOT" "${USER_ARGS[@]}" --output_dir "$OUTPUT_DIR"

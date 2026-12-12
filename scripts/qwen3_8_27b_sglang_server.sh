#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${QWEN38_SGLANG_STATE_DIR:-$ROOT_DIR/.runtime/qwen38-sglang-server}"
LOG_DIR="$ROOT_DIR/logs/$(date +%F)"
PID_FILE="$STATE_DIR/run.pid"
PGID_FILE="$STATE_DIR/run.pgid"
LOG_FILE="${QWEN38_SGLANG_LOG_FILE:-$LOG_DIR/qwen38_27b_sglang.log}"
CONFIG_FILE="$STATE_DIR/launch.env"

MODEL="${QWEN38_SGLANG_MODEL:-/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8}"
PYTHON="${QWEN38_SGLANG_PYTHON:-$ROOT_DIR/.venv-inscope/bin/python}"
CUDA_ROOT="${QWEN38_SGLANG_CUDA_HOME:-/data/djs/cuda-13.0/nvidia/cu13}"
MODEL_OVERRIDES='{"language_model_only":true}'
MODEL_OVERRIDES="${QWEN38_SGLANG_JSON_MODEL_OVERRIDE_ARGS:-$MODEL_OVERRIDES}"
GPUS="${QWEN38_SGLANG_GPUS:-6,7}"
HOST="${QWEN38_SGLANG_HOST:-0.0.0.0}"
PORT="${QWEN38_SGLANG_PORT:-8010}"
NCCL_PORT="${QWEN38_SGLANG_NCCL_PORT:-$((PORT + 1000))}"
CONTEXT="${QWEN38_SGLANG_CONTEXT:-131072}"
MAX_RUNNING_REQUESTS="${QWEN38_SGLANG_MAX_RUNNING_REQUESTS:-128}"
CONTINUOUS_DECODE_STEPS="${QWEN38_SGLANG_CONTINUOUS_DECODE_STEPS:-1}"
ENABLE_MIXED_CHUNK="${QWEN38_SGLANG_ENABLE_MIXED_CHUNK:-0}"
mixed_chunk_args=()
if [[ "$ENABLE_MIXED_CHUNK" == 1 ]]; then
  mixed_chunk_args=(--enable-mixed-chunk)
fi
MAMBA_CACHE_SIZE="${QWEN38_SGLANG_MAMBA_CACHE_SIZE:-640}"
MAMBA_SSM_DTYPE="${QWEN38_SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"
MEM_FRACTION_STATIC="${QWEN38_SGLANG_MEM_FRACTION_STATIC:-0.90}"
TP_SIZE="${QWEN38_SGLANG_TP_SIZE:-2}"
DP_SIZE="${QWEN38_SGLANG_DP_SIZE:-1}"
nccl_args=()
if [[ "$DP_SIZE" == 1 ]]; then
  nccl_args=(--nccl-port "$NCCL_PORT")
else
  NCCL_PORT=auto
fi
SERVED_MODEL="${QWEN38_SGLANG_SERVED_MODEL:-Qwen/Qwen3.8-27B}"
TOOL_PARSER="${QWEN38_SGLANG_TOOL_PARSER:-qwen3_coder}"
REASONING_PARSER="${QWEN38_SGLANG_REASONING_PARSER-qwen3}"
reasoning_parser_args=()
if [[ -n "$REASONING_PARSER" ]]; then
  reasoning_parser_args=(--reasoning-parser "$REASONING_PARSER")
fi
LOAD_BALANCE_METHOD="${QWEN38_SGLANG_LOAD_BALANCE_METHOD:-auto}"

read_pid() { [[ -f "$1" ]] && tr -d '[:space:]' <"$1" || true; }
alive() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }
group_alive() { [[ -n "$1" ]] && kill -0 -- "-$1" 2>/dev/null; }

status() {
  local pid pgid
  pid="$(read_pid "$PID_FILE")"
  pgid="$(read_pid "$PGID_FILE")"
  if alive "$pid"; then
    echo "SGLang server is running"
    echo "pid: $pid"
    echo "pgid: ${pgid:-unknown}"
  else
    echo "SGLang server is stopped"
    return 1
  fi
  if [[ -f "$CONFIG_FILE" ]]; then
    local MODEL GPUS PORT CONTEXT MAX_RUNNING_REQUESTS MAMBA_CACHE_SIZE MEM_FRACTION_STATIC LOG_FILE TP_SIZE DP_SIZE
    source "$CONFIG_FILE"
    echo "python: ${PYTHON:-unknown}"
    echo "model: $MODEL"
    echo "gpus: $GPUS"
    echo "parallel: TP=${TP_SIZE:-unknown} DP=${DP_SIZE:-unknown}"
    echo "port: $PORT"
    echo "context: $CONTEXT"
    echo "model overrides: $MODEL_OVERRIDES"
    echo "max running requests: $MAX_RUNNING_REQUESTS"
    echo "continuous decode steps: ${CONTINUOUS_DECODE_STEPS:-1}"
    echo "mixed chunk: ${ENABLE_MIXED_CHUNK:-0}"
    echo "mamba cache size: $MAMBA_CACHE_SIZE"
    echo "static memory fraction: ${MEM_FRACTION_STATIC:-0.90}"
    echo "log: $LOG_FILE"
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo "ready: yes"
    else
      echo "ready: no (check log)"
    fi
  else
    echo "launch config: unknown (started before config recording)"
  fi
  echo "stop: QWEN38_SGLANG_STATE_DIR=$STATE_DIR $0 stop"
}

start() {
  local pid
  pid="$(read_pid "$PID_FILE")"
  if alive "$pid" || group_alive "$(read_pid "$PGID_FILE")"; then
    status
    return 0
  fi
  [[ -d "$MODEL" ]] || { echo "missing model: $MODEL" >&2; return 1; }
  [[ -x "$PYTHON" ]] || { echo "missing python: $PYTHON" >&2; return 1; }
  mkdir -p "$STATE_DIR" "$LOG_DIR" "$(dirname "$LOG_FILE")"
  printf 'PYTHON=%q\nCUDA_ROOT=%q\nMODEL_OVERRIDES=%q\nMODEL=%q\nGPUS=%q\nPORT=%q\nCONTEXT=%q\nMAX_RUNNING_REQUESTS=%q\nTP_SIZE=%q\nMAMBA_CACHE_SIZE=%q\nMEM_FRACTION_STATIC=%q\nMAMBA_SSM_DTYPE=%q\nLOG_FILE=%q\n' \
    "$PYTHON" "$CUDA_ROOT" "$MODEL_OVERRIDES" "$MODEL" "$GPUS" "$PORT" "$CONTEXT" "$MAX_RUNNING_REQUESTS" "$TP_SIZE" "$MAMBA_CACHE_SIZE" "$MEM_FRACTION_STATIC" "$MAMBA_SSM_DTYPE" "$LOG_FILE" >"$CONFIG_FILE"
  printf 'CONTINUOUS_DECODE_STEPS=%q\n' "$CONTINUOUS_DECODE_STEPS" >>"$CONFIG_FILE"
  printf 'ENABLE_MIXED_CHUNK=%q\n' "$ENABLE_MIXED_CHUNK" >>"$CONFIG_FILE"
  printf 'NCCL_PORT=%q\n' "$NCCL_PORT" >>"$CONFIG_FILE"
  printf 'DP_SIZE=%q\n' "$DP_SIZE" >>"$CONFIG_FILE"
  nohup setsid env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    CUDA_HOME="$CUDA_ROOT" PATH="$(dirname "$PYTHON"):$CUDA_ROOT/bin:$PATH" \
    SGLANG_JIT_DEEPGEMM_PRECOMPILE="${SGLANG_JIT_DEEPGEMM_PRECOMPILE:-0}" \
    CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" -m sglang.launch_server \
    --model-path "$MODEL" --tokenizer-path "$MODEL" \
    --json-model-override-args "$MODEL_OVERRIDES" \
    --served-model-name "$SERVED_MODEL" \
    --host "$HOST" --port "$PORT" --tp-size "$TP_SIZE" --dp-size "$DP_SIZE" --load-balance-method "$LOAD_BALANCE_METHOD" \
    "${nccl_args[@]}" \
    --context-length "$CONTEXT" --mem-fraction-static "$MEM_FRACTION_STATIC" \
    --max-running-requests "$MAX_RUNNING_REQUESTS" --chunked-prefill-size 8192 \
    --num-continuous-decode-steps "$CONTINUOUS_DECODE_STEPS" \
    "${mixed_chunk_args[@]}" \
    --mamba-ssm-dtype "$MAMBA_SSM_DTYPE" --max-mamba-cache-size "$MAMBA_CACHE_SIZE" \
    --sampling-defaults openai "${reasoning_parser_args[@]}" --tool-call-parser "$TOOL_PARSER" \
    --constrained-json-max-whitespace-cnt 4 \
    "$@" \
    >"$LOG_FILE" 2>&1 < /dev/null &
  pid="$!"
  echo "$pid" >"$PID_FILE"
  echo "$pid" >"$PGID_FILE"
  status
}

stop() {
  local pid pgid
  pid="$(read_pid "$PID_FILE")"
  pgid="$(read_pid "$PGID_FILE")"
  if [[ -n "$pgid" ]]; then kill -TERM -- "-$pgid" 2>/dev/null || true; elif alive "$pid"; then kill -TERM "$pid"; fi
  for _ in $(seq 1 15); do
    if ! group_alive "$pgid" && ! alive "$pid"; then break; fi
    sleep 1
  done
  if group_alive "$pgid"; then kill -KILL -- "-$pgid" 2>/dev/null || true; fi
  if alive "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
  rm -f "$PID_FILE" "$PGID_FILE" "$CONFIG_FILE"
  echo "SGLang server stopped"
}

case "${1:-status}" in
  start) shift; start "$@" ;;
  status) status ;;
  stop) stop ;;
  *) echo "usage: $0 {start|status|stop}" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="/DATA/disk1/djs/venvs/flashinfer-0.7.2:$root:$root/refs/sglang-inscope-runtime/python:$root/.environment-layers/featurize"
export FLASHINFER_WORKSPACE_BASE=/DATA/disk2/workspace/djs
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export QWEN38_SGLANG_STATE_DIR="$root/.runtime/auditor-introspect"
export QWEN38_SGLANG_LOG_FILE="$QWEN38_SGLANG_STATE_DIR/server.log"
export QWEN38_SGLANG_CUDA_HOME=/usr/local/cuda
export QWEN38_SGLANG_GPUS="${QWEN38_SGLANG_GPUS:-2,3}" QWEN38_SGLANG_TP_SIZE=1 QWEN38_SGLANG_DP_SIZE="${QWEN38_SGLANG_DP_SIZE:-2}"
export QWEN38_SGLANG_PORT=8569 QWEN38_SGLANG_SERVED_MODEL=Qwen/Qwen3.8-27B-FP8
export QWEN38_SGLANG_MAX_RUNNING_REQUESTS=128 QWEN38_SGLANG_MAMBA_CACHE_SIZE=640
export QWEN38_SGLANG_MEM_FRACTION_STATIC=0.90
exec bash "$root/scripts/qwen3_8_27b_sglang_server.sh" "${1:-status}" \
 --host 127.0.0.1 --cuda-graph-backend-prefill disabled --decode-attention-backend flashinfer --enable-deterministic-inference

#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/../.. && pwd)"
out="$root/results/introspect-atbench-qwen38-fp8-20261207/server"
model=/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8
overrides='{"language_model_only":true,"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}}'
for gpu in "$@"; do
    QWEN38_SGLANG_STATE_DIR="$out/state-$gpu" QWEN38_SGLANG_LOG_FILE="$out/engine-$gpu.log" \
    QWEN38_SGLANG_MODEL="$model" QWEN38_SGLANG_GPUS="$gpu" QWEN38_SGLANG_PORT="$((18671 + gpu))" \
    QWEN38_SGLANG_NCCL_PORT="$((28671 + gpu))" \
    QWEN38_SGLANG_HOST=127.0.0.1 QWEN38_SGLANG_CONTEXT=1000000 QWEN38_SGLANG_TP_SIZE=1 \
    QWEN38_SGLANG_MAX_RUNNING_REQUESTS=64 QWEN38_SGLANG_MAMBA_CACHE_SIZE=256 \
    QWEN38_SGLANG_MEM_FRACTION_STATIC=.923 QWEN38_SGLANG_CONTINUOUS_DECODE_STEPS=8 \
    QWEN38_SGLANG_CUDA_HOME=/usr/local/cuda-13.0 \
    QWEN38_SGLANG_JSON_MODEL_OVERRIDE_ARGS="$overrides" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    SGLANG_ENABLE_FEATURE_CAPTURE=0 SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 \
    bash "$root/scripts/qwen3_8_27b_sglang_server.sh" start \
      --disable-prefill-cuda-graph --cuda-graph-max-bs-decode 64 --prefill-max-requests 24 \
      --speculative-algorithm NEXTN --speculative-num-steps 2 \
      --speculative-eagle-topk 1 --speculative-num-draft-tokens 3
done

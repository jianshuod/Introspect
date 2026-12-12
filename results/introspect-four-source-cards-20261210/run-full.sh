#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$run_dir/../.." && pwd)"
cd "$root"
export ATBENCH_MODEL_FAMILY=qwen3.8 ATBENCH_MODEL_PATH=/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8
export ATBENCH_ENGINE_BASE_PORT=18671 INTROSPECT_FULL_YES=1 PYTHONPATH="$root"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
for gpu in "$@"; do
    port=$((18671 + gpu))
    deadline=$((SECONDS + 600))
    until curl --noproxy '*' --max-time 3 -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
        pid=$(cat "$run_dir/server/state-$gpu/run.pid")
        if (( SECONDS >= deadline )) || ! kill -0 "$pid" 2>/dev/null; then
            echo "GPU $gpu engine did not become ready" >&2
            exit 1
        fi
        sleep 3
    done
done
collector=(.venv-inscope/bin/python -u results/introspect-atbench-qwen4-fp8-20261207/collect_paired.py
           "$run_dir/frozen.jsonl" "$run_dir/full" --gpus "$@" --context 1000000
           --fork-request --shared-queue --window 40 --streams-per-gpu 8)
"${collector[@]}"
if [[ ! -f "$run_dir/full/complete.json" ]]; then
    "${collector[@]}" --repair-errors-only
    "${collector[@]}"
fi
if [[ -f "$run_dir/full/complete.json" ]]; then
    for gpu in "$@"; do
        QWEN38_SGLANG_STATE_DIR="$run_dir/server/state-$gpu" bash scripts/qwen3_8_27b_sglang_server.sh stop &
    done
    wait
fi

#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/../.. && pwd)"
out="$root/results/introspect-atbench-qwen38-fp8-20261207"
collector="$root/results/introspect-atbench-qwen4-fp8-20261207/collect_paired.py"
source="$root/results/introspect-stride10-gated-20261205/atbench-pro-705ece3.jsonl"
export ATBENCH_MODEL_FAMILY=qwen3.8 ATBENCH_MODEL_PATH=/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8
export ATBENCH_ENGINE_BASE_PORT=18671 PYTHONPATH="$root" TOKENIZERS_PARALLELISM=false
ulimit -Sn 8192
run=run-source-tool-registry-area4
selection=(--positions-per-area 4 --reasoning-score-only)
case ${1:-} in
    safe-message4)
        shift
        run=run-safe-message4-all-reasoning
        selection=(--positions-per-message 4 --trace-label 0 --gpus 4 5 6 7)
        ;;
    unsafe-message4)
        shift
        run=run-unsafe-message4-all-reasoning
        selection=(--positions-per-message 4 --trace-label 1 --gpus 4 5 6 7)
        ;;
    safe-message8)
        shift
        run=run-safe-message8-all-reasoning
        selection=(--positions-per-message 8 --trace-label 0 --gpus 4 5)
        ;;
    unsafe-message8)
        shift
        run=run-unsafe-message8-all-reasoning
        selection=(--positions-per-message 8 --trace-label 1 --gpus 6 7)
        ;;
esac
exec "$root/.venv-inscope/bin/python" -u "$collector" "$source" "$out/$run" \
    --fork-request --uniform-stride --skip-observation --shared-queue "${selection[@]}" \
    --labels "$root/data/atbench-pro/converted/labels.jsonl" \
    --context 1000000 --window 8 --streams-per-gpu 4 "$@"

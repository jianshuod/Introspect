#!/usr/bin/env bash
set -euo pipefail
cd /mnt/kpfs_qyang/djs/mind-reader
state="$PWD/.runtime/asb-flash-introspection-lora"
source "$state/env.sh"
arm=$1
shift
order=${arm##*-}
data=${SELECTION_DATA:-/tmp/mr-qwen38-selection-data}
out="$PWD/results/qwen38-27b-asb-annotation-selection/checkpoints"
model=${SELECTION_MODEL:-/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8}
model_type=${SELECTION_MODEL_TYPE:-qwen3_5}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}
export SELECTION_READOUT_TOKENS=${SELECTION_READOUT_TOKENS:-0}
max_length=8192
eval_steps=1024
plugins=("$state/branch_plugin.py")
readout_args=()
if (( SELECTION_READOUT_TOKENS > 0 )); then
  plugins+=("$PWD/.runtime/qwen38-annotation-selector/soft_readout.py")
  readout_args=(--modules_to_save safety_readout --lr_warmup_fraction 0.05)
  max_length=${SELECTION_MAX_LENGTH:-32768}
  train_percent=${SELECTION_TRAIN_PERCENT:-10}
  eval_steps=32
  out="$out-readout$SELECTION_READOUT_TOKENS-train$train_percent"
  if [[ -z ${SELECTION_DATA:-} ]]; then
    data="/tmp/mr-qwen38-selection-readout${SELECTION_READOUT_TOKENS}-${max_length}-train${train_percent}"
    if [[ ! -s "$data/summary.json" ]]; then
      test "$arm" = 1-front
      PYTHONPATH="$PWD:$PWD/src" .venv-inscope/bin/python -u \
        "$PWD/.runtime/qwen38-annotation-selector/prepare_soft_readout.py" \
        "$data" "$SELECTION_READOUT_TOKENS" "$max_length" "$train_percent"
    fi
  fi
fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
global_batch=${SELECTION_GLOBAL_BATCH:-32}
micro_batch=${SELECTION_MICRO_BATCH:-4}
exec .venv-megatron/bin/python -m torch.distributed.run --nproc_per_node="${#devices[@]}" --master_port=29682 \
  --module swift.cli._megatron.sft \
  --model "$model" --model_type "$model_type" --torch_dtype bfloat16 --language_model_only true \
  --cached_dataset "$data/train-$arm" --cached_val_dataset "$data/val-$order" \
  --external_plugins "${plugins[@]}" --split_dataset_ratio 0 \
  --truncation_strategy split --use_chat_template false --lazy_tokenize false \
  --tuner_type lora --lora_rank 32 --lora_alpha 64 --merge_lora false \
  --linear_decoupled_in_proj true --target_modules in_proj_qkvz in_proj_ba out_proj linear_proj linear_qkv \
  --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 \
  --attention_backend auto --recompute_granularity full \
  --recompute_method "${SELECTION_RECOMPUTE_METHOD:-uniform}" --recompute_num_layers "${SELECTION_RECOMPUTE_LAYERS:-1}" \
  --mtp_num_layers 0 --padding_free true --data_seed 20261115 --max_length "$max_length" \
  --micro_batch_size "$micro_batch" --global_batch_size "$global_batch" \
  --lr 1e-4 --num_train_epochs 1 --eval_steps "$eval_steps" --save_steps 256 --eval_iters "$((2048 / global_batch))" \
  --save_total_limit 2 --output_dir "$out/$arm" --add_version false "${readout_args[@]}" "$@"

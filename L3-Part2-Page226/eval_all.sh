#!/usr/bin/env bash
set -euo pipefail

cd "${1:?pass the remote project directory}"
root=$PWD
shift
export HF_HOME="$root/cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$root/cache/xdg" TMPDIR="$root/cache/tmp"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
if [[ $# == 0 ]]; then set -- original warm sft grpo; fi
for stage in "$@"; do
  base="$root/models/common-sft"
  extra=()
  case "$stage" in
    original) base="$root/models/Qwen2.5-1.5B-Instruct" ;;
    warm) ;;
    sft|grpo)
      shopt -s nullglob
      checkpoints=(runs/"$stage"/checkpoint-*)
      [[ ${#checkpoints[@]} == 1 ]]
      extra=(--adapter "${checkpoints[0]}")
      ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
  esac
  split=${EVAL_SPLIT:-test}
  out="$root/runs/eval-$split-$stage"
  if [[ -s "$out/summary.json" && -s "$out/outputs.jsonl" ]]; then
    printf 'Reusing finished evaluation: %s\n' "$out"
    continue
  fi
  "$root/.venv/bin/python" "$root/code/evaluate.py" eval --base "$base" ${extra[@]+"${extra[@]}"} \
    --dataset "$root/data/$split-rl.jsonl" --out "$out" \
    2>&1 | tee "$root/logs/eval-$split-$stage.log"
done

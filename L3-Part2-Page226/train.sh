#!/usr/bin/env bash
set -euo pipefail

root=${1:?pass the remote project directory}
stage=${2:?warm, merge, sft, grpo, or smoke}
cd "$root"
root=$PWD
export PATH="$root/.venv/bin:$PATH"
export HF_HOME="$root/cache/huggingface" MODELSCOPE_CACHE="$root/cache/modelscope"
export XDG_CACHE_HOME="$root/cache/xdg" PYTHONPATH="$root/code${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$root/cache/tmp" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" logs runs
model="$root/models/Qwen2.5-1.5B-Instruct"
warm="$root/models/common-sft"
run="$root/runs/$stage"

case "$stage" in
  merge)
    shopt -s nullglob
    checkpoints=(runs/warm/checkpoint-*)
    [[ ${#checkpoints[@]} == 1 ]]
    python "$root/code/evaluate.py" merge "$model" "${checkpoints[0]}" "$warm"
    exit
    ;;
  warm|sft|grpo|smoke) ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac

if [[ -e "$run" ]]; then
  echo "Refusing to overwrite $run" >&2
  exit 2
fi

common=(--model_type qwen2_5 --train_type lora --torch_dtype bfloat16 --lora_rank 8 --lora_alpha 16
        --target_modules all-linear --max_length 768 --gradient_accumulation_steps 1
        --gradient_checkpointing false --num_train_epochs 1 --lr_scheduler_type constant
        --seed 42 --data_seed 42 --dataset_num_proc 1 --dataloader_num_workers 0
        --logging_steps 1 --save_strategy epoch --save_total_limit 1 --eval_strategy no
        --report_to none --output_dir "$run" --add_version false)

case "$stage" in
  warm) cmd=(swift sft --model "$model" --dataset "$root/data/warm-sft.jsonl"
             --per_device_train_batch_size 8 --learning_rate 1e-4) ;;
  sft) cmd=(swift sft --model "$warm" --dataset "$root/data/branch-sft.jsonl"
            --per_device_train_batch_size 2 --learning_rate 5e-5) ;;
  grpo|smoke)
    cmd=(swift rlhf --rlhf_type grpo --model "$warm" --dataset "$root/data/branch-rl.jsonl"
         --external_plugins "$root/code/reward.py" --reward_funcs hw_gsm8k_exact
         --use_vllm false --num_generations 4 --max_completion_length 192
         --temperature 0.9 --per_device_train_batch_size 8 --learning_rate 5e-6
         --loss_type grpo --scale_rewards group --beta 0 --log_completions true)
    if [[ $stage == smoke ]]; then cmd+=(--max_steps 2); fi
    ;;
esac
printf '%q ' "${cmd[@]}" "${common[@]}" > "logs/$stage.command"
printf '\n' >> "logs/$stage.command"
python "$root/code/run_timed.py" "logs/$stage.time" "${cmd[@]}" "${common[@]}" 2>&1 | tee "logs/$stage.log"

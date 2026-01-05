#!/usr/bin/env bash
set -euo pipefail

CONDA_EXE=""
if command -v conda >/dev/null 2>&1; then
  CONDA_EXE="$(command -v conda)"
elif [[ -x "$HOME/miniconda3/bin/conda" ]]; then
  CONDA_EXE="$HOME/miniconda3/bin/conda"
elif [[ -x "$HOME/anaconda3/bin/conda" ]]; then
  CONDA_EXE="$HOME/anaconda3/bin/conda"
fi

if [[ -n "$CONDA_EXE" ]]; then
  CONDA_BASE="$("$CONDA_EXE" info --base)"
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate entity_matching
else
  echo "Conda not found; please activate your environment manually."
fi

# Hugging Face cache (local default)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Preparing GPU layout: 1 GPU for PPO"
TRAIN_GPU="${TRAIN_GPU:-0}"
echo "Training GPU: $TRAIN_GPU"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set. Export it before running this script."
  exit 1
fi

MODEL_NAME="${MODEL_NAME:-openai/gpt-4o-mini}"
BASE_URL="${BASE_URL:-https://openrouter.ai/api/v1}"
DEVICE="${DEVICE:-cuda}"

export CUDA_VISIBLE_DEVICES="$TRAIN_GPU"
echo "Starting PPO training on GPU $CUDA_VISIBLE_DEVICES ..."
python ppo_train_em_main.py \
  --load_model path/to/the/model/saved/from/train_stage_2.sh/models/best_model.zip \
  --proj_path path/to/the/model/saved/from/train_stage_2.sh/models/random_projections.npz \
  --train_file data/llm4em/abt-buy.csv \
  --model "$MODEL_NAME" \
  --base_url "$BASE_URL" \
  --use_flan_for matching,compare \
  --match_model google/flan-t5-xl \
  --compare_model google/flan-t5-xl \
  --n_envs 16 --n_steps 2048 --batch_size 1024 \
  --eval_freq 15000 --eval_full_val \
  --total_timesteps 5000000 \
  --eval_n_train 340 --eval_stratify \
  --min_delta 0.001 --consec_improve 2 \
  --action_history_len 15 \
  --ensure_positive_prob 1.0 \
  --learning_rate 8e-5 --learning_rate_end 1e-5 \
  --use_embeddings \
  --price_in_matching 0.000105,0.000105 --price_out_matching 0.000105,0.000105 \
  --price_in_comparing 0.000105,0.000105 --price_out_comparing 0.000105,0.000105 \
  --price_in_selecting 0.00015,0.00015 --price_out_selecting 0.0006,0.0006 \
  --patience 70 \
  --device "$DEVICE"

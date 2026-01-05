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

DEVICE="${DEVICE:-cuda}"

python ppo_train_em_main.py \
  --load_model path/to/the/model/saved/from/train_stage_1.sh/models/best_model.zip \
  --proj_path path/to/the/model/saved/from/train_stage_1.sh/models/random_projections.npz \
  --train_file data/llm4em/abt-buy.csv \
  --simulator --perfect_simulator --sim_select_only \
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
  --learning_rate 8e-5 --learning_rate_end 2e-5 \
  --use_embeddings \
  --patience 60 \
  --device "$DEVICE"

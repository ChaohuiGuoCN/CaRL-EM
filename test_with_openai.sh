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

# path to Hugging Face cache directory
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set. Export it before running this script."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="runs/ppo"
MODEL_PATH="$MODEL_DIR/models/best_model.zip"
PROJ_PATH="$MODEL_DIR/models/random_projections.npz"

DATA_DIR="data/llm4em"

TEST_FILES=(
  "amazon-google.csv"
  "dblp-acm.csv"
  "dblp-scholar.csv"
  "imdb-tmdb.csv"
  "imdb-tvdb.csv"
  "tmdb-tvdb.csv"
  "walmart-amazon.csv"
)



DEVICE="${DEVICE:-cuda}"

for f in "${TEST_FILES[@]}"; do
  TEST_PATH="$DATA_DIR/$f"
  if [[ ! -f "$TEST_PATH" ]]; then
    echo "Data file not found: $TEST_PATH (skipping)"
    continue
  fi

  echo "========================================"
  echo "start：$f"
  echo "model：$MODEL_PATH"
  echo "projection：$PROJ_PATH"
  echo "data：$TEST_PATH"
  echo "========================================"

  python ppo_train_em_main.py \
    --load_model "$MODEL_PATH" \
    --proj_path "$PROJ_PATH" \
    --test_file "$TEST_PATH" \
    --test_only \
    --model 'openai/gpt-4o-mini' \
    --base_url "https://openrouter.ai/api/v1" \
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
    --learning_rate 8e-5 --learning_rate_end 3e-5 \
    --use_embeddings \
    --patience 60 \
    --price_in_matching 0.000105,0.000105 --price_out_matching 0.000105,0.000105 \
    --price_in_comparing 0.000105,0.000105 --price_out_comparing 0.000105,0.000105 \
    --price_in_selecting 0.00015,0.00015 --price_out_selecting 0.0006,0.0006 \
    --device "$DEVICE"

  echo "Complete：$f"
done

echo "All tests completed."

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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Find an unused port
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "Found an available port: $PORT"

# vLLM server is started in the background
echo "Starting vLLM server in the background..."

MODEL_NAME="${MODEL_NAME:-openai/gpt-oss-20b}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"


python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_NAME" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --uvicorn-log-level warning \
    --disable-uvicorn-access-log \
    --disable-log-requests \
    --served-model-name "$MODEL_NAME" \
    &


SERVER_PID=$!
echo "vLLM Server started with PID: $SERVER_PID on model $MODEL_NAME"

trap "echo 'Cleaning up server process $SERVER_PID'; kill $SERVER_PID 2>/dev/null" EXIT

echo "Waiting for vLLM server to be ready on port $PORT (/health)..."
WAIT_TIME=0
MAX_WAIT=1800
HEALTH_URL="http://127.0.0.1:$PORT/health"
until curl -fsS "$HEALTH_URL" >/dev/null 2>&1 || [ $WAIT_TIME -ge $MAX_WAIT ]; do
  sleep 5
  WAIT_TIME=$((WAIT_TIME + 5))
  echo "Still waiting... (${WAIT_TIME}s / ${MAX_WAIT}s)"
done

if [ $WAIT_TIME -ge $MAX_WAIT ]; then
  echo "[ERROR] Server failed to start within $MAX_WAIT seconds. Exiting."
  exit 1
fi
echo "Server is ready!"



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
    --no_run_logs \
    --model $MODEL_NAME \
    --base_url "http://localhost:$PORT/v1" \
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
    --price_in_selecting 0.00005,0.0001 --price_out_selecting 0.0002,0.0005 \
    --device cuda

  echo "Complete：$f"
done

echo "All tests completed."

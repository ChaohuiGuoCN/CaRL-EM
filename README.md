# CaRL-EM
CaRL-EM: Cost-Aware Reinforcement Learning for Entity Matching with LLMs

Create the `entity_matching` environment from `requirements.txt`.

## Testing

### Local vLLM
This script starts a local vLLM OpenAI-compatible server and runs the test suite.

```bash
# optional overrides
export HF_TOKEN=your_hf_token
export MODEL_NAME=openai/gpt-oss-20b
export TP_SIZE=1
export GPU_MEM_UTIL=0.85

bash test_shuffle.sh
```

Notes:
- The script finds a free local port, starts vLLM in the background, then runs all datasets.
- It activates the `entity_matching` conda env if available.
- Hugging Face cache defaults to `$HOME/.cache/huggingface` (override via `HF_HOME`).

### OpenAI/OpenRouter API
This script runs tests against a hosted OpenAI-compatible endpoint.

```bash
# optional overrides
export HF_HOME="$HOME/.cache/huggingface"
export DEVICE=cuda   # or cpu
export OPENAI_API_KEY=your_api_key # OpenAI or OpenRouter API, default it uses openrouter

bash test_with_openai_shuffle.sh
```

Notes:
- By default it uses `https://openrouter.ai/api/v1` and `openai/gpt-4o-mini`.
- Edit the script to change model or endpoint.
- The script auto-activates the `entity_matching` conda env if available; otherwise activate manually.
- Do not hardcode API keys in scripts; set `OPENAI_API_KEY` in your shell or load it from a local `.env` file (and keep it out of version control).


## train a new model from scratch
By default, only data/llm4em/abt-buy.csv is used as the training dataset
- Stage 1 (`train_stage_1.sh`): train match/compare/select with the simulator.
- Stage 2 (`train_stage_2.sh`): load Stage 1 outputs, switch match/compare to real LLMs, keep select as simulator.
- Stage 3 (`train_stage_3.sh`): load Stage 2 outputs, switch select to a real LLM.

> This project is a cleaned-up version derived from the original project, processed using a large-scale model.

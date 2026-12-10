# Source on the pod before running anything: . scripts/pod_env.sh
export HF_HOME=/workspace/hf
set -a
[ -f .env ] && . ./.env
set +a
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false

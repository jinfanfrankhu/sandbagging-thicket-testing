# Source on the pod before running anything: . scripts/pod_env.sh
export HF_HOME=/workspace/hf
if [ -f .env ]; then
  sed -i 's/\r$//' .env
  set -a; . ./.env; set +a
fi
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0

#!/usr/bin/env bash
# Pod setup. Run from /workspace/sandbagging-thicket-testing after cloning the repo and
# copying .env (HF_TOKEN) into it. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/hf
mkdir -p /workspace/hf /workspace/logs
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
python - <<'EOF'
import torch, vllm, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "transformers", transformers.__version__)
EOF
python -m pip freeze > /workspace/logs/pip_freeze.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

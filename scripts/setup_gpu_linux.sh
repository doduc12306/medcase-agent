#!/usr/bin/env bash
set -euo pipefail

# Unified Linux GPU setup script for:
#   - Google Colab Pro (L4 24GB / A100 40GB)
#   - Windows RTX 5080 (16GB Blackwell sm_120) via WSL2 Ubuntu

echo "=== 1. System CJK Font for Cantonese (HK) PDF Export ==="
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq || apt-get update -qq
  sudo apt-get install -y -qq fonts-noto-cjk || apt-get install -y -qq fonts-noto-cjk
fi

echo "=== 2. Check GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== 3. Install PyTorch (CUDA 12.8 for RTX 5080 Blackwell / compatible with L4 & A100) ==="
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "=== 4. Install Project + Medical + GPU Dependencies ==="
pip install -e ".[dev,medical,gpu]"

echo "=== 5. Verify CUDA & Prepare Golden Cases ==="
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python scripts/prepare_golden_cases.py

echo "Setup complete. Copy .env.example to .env, set HF_TOKEN and RUNTIME_MODE=colab (or local-gpu), and start uvicorn."

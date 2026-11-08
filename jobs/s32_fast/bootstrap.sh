#!/usr/bin/env bash
# Runs ON the Colab VM. Rebuilds the locked env with CUDA torch (from the 10 Oct bootstrap; + unset UV_SYSTEM_PYTHON).
set -euo pipefail
unset UV_SYSTEM_PYTHON
rm -rf /content/repo && mkdir -p /content/repo && tar -xf /content/repo.tar -C /content/repo
cd /content/repo
command -v uv >/dev/null || pip install -q uv
uv venv -q -p 3.12 .venv
uv export --frozen --no-hashes --no-emit-project --extra dev | grep -v -E '^torch(vision)?==' > /tmp/req.txt
VIRTUAL_ENV=/content/repo/.venv uv pip install -q -r /tmp/req.txt
VIRTUAL_ENV=/content/repo/.venv uv pip install -q torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=/content/repo/.venv uv pip install -q -e . --no-deps
mkdir -p /root/thesis/weights
if [ "${SKIP_DRUNET_DOWNLOAD:-0}" != 1 ]; then
  [ -f /root/thesis/weights/drunet_color.pth ] || wget -q -P /root/thesis/weights https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth
fi
.venv/bin/python -c "import torch, gyrorestore; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

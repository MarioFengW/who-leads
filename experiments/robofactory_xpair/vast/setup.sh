#!/bin/bash
# One-time setup on a fresh Vast.ai RTX 4090 box ("PyTorch Vulkan (RoboFactory)" template, native NVIDIA Vulkan).
# Usage (on the box, from this folder): bash setup.sh
# Gives: ~/rfenv (py3.9 venv), ~/RoboFactory at 218216f + robofactory.patch + robofactory_rx.patch, assets.
set -e
D=$(cd $(dirname $0) && pwd)
# some hosts ship the NVIDIA Vulkan driver without an ICD file; without it SAPIEN renders ~10x slower
mkdir -p /etc/vulkan/icd.d
[ -n "$(ls /etc/vulkan/icd.d /usr/share/vulkan/icd.d 2>/dev/null | grep -i nvidia)" ] || \
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.277"}}' > /etc/vulkan/icd.d/nvidia_icd.json
command -v uv >/dev/null || pip install -q uv
[ -d ~/rfenv ] || uv venv -p 3.9 ~/rfenv
source ~/rfenv/bin/activate
uv pip install -q "setuptools<70" wheel
uv pip install -q -r $D/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
if [ ! -d ~/RoboFactory ]; then
  git clone -q https://github.com/MARS-EAI/RoboFactory ~/RoboFactory
  cd ~/RoboFactory && git checkout -q 218216f
  git apply $D/../robofactory.patch && git apply $D/../robofactory_rx.patch
fi
cd ~/RoboFactory && uv pip install -q -e . --no-deps
cd robofactory && [ -d assets/objects ] || python script/download_assets.py
mkdir -p data/h5_data data/zarr_data ~/rf_logs
python -c "import torch, sapien, mani_skill; print('torch', torch.__version__, torch.cuda.is_available())"
echo "setup ok"

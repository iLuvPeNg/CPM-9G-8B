#!/usr/bin/env bash
# Idempotent environment setup executed INSIDE the CoreX container on each node.
# Checks if all required packages (NumPy 1.26.4, Transformers 4.44.0, OpenDelta,
# CoreX BF16 BMTrain, flash_attn shim) are already installed; installs missing items cleanly.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

FORCE_INSTALL="${FORCE_INSTALL:-0}"
DIST_PACKAGES="/usr/local/lib/python3.12/dist-packages"
BMTRAIN_TAR="${RUNTIME_DIR}/.pkg_cache/bmtrain_corex.tar.gz"

ln -sfn /usr/bin/python3 /usr/bin/python

check_env() {
  python - <<'EOF'
import torch, numpy, bmtrain, flash_attn, transformers, opendelta, h5py, einops, tensorboardX, sentencepiece, datasets
assert numpy.__version__.startswith("1."), f"Expected NumPy 1.x, got {numpy.__version__}"
assert bmtrain.C.is_bf16_supported() == 1, "BMTrain BF16 support is not enabled"
print(f"[ENV READY] torch={torch.__version__} numpy={numpy.__version__} transformers={transformers.__version__} bf16=1")
EOF
}

if [[ "${FORCE_INSTALL}" != "1" ]] && check_env 2>/dev/null; then
  exit 0
fi

echo "==> [$(hostname)] Installing system & Python dependencies..."
apt-get update -qq && apt-get install -y -qq python3-tk unzip >/dev/null

pip install --no-cache-dir \
  "numpy==1.26.4" \
  "setuptools==80.9.0" \
  "transformers==4.44.0" \
  "h5py<3.13" \
  "matplotlib<3.10" \
  "scipy<1.15" \
  "scikit-learn<1.6" \
  "pandas<2.3" \
  "pyarrow<18" \
  "datasets==4.0.0" \
  tensorboardX datamodel_code_generator jsonschema sentencepiece \
  decorator rich web.py gitpython einops pybind11 "delta-center-client==0.0.4"

pip install --no-cache-dir --no-deps opendelta

echo "==> [$(hostname)] Installing flash_attn CoreX shim..."
rm -rf "${DIST_PACKAGES}/flash_attn"
cp -a "${MULTI_NODE_DIR}/flash_attn_shim" "${DIST_PACKAGES}/flash_attn"

echo "==> [$(hostname)] Installing CoreX BMTrain..."
if [[ -f "${BMTRAIN_TAR}" ]]; then
  tar -xzf "${BMTRAIN_TAR}" -C "${DIST_PACKAGES}"
elif [[ -d "${BMTRAIN_SRC_DIR}" ]]; then
  cd "${BMTRAIN_SRC_DIR}"
  CUDA_HOME=/usr/local/corex \
  NCCL_INCLUDE_DIR=/usr/local/corex/include \
  NCCL_LIB_DIR=/usr/local/corex/lib64 \
  pip install --no-deps --no-build-isolation .
else
  echo "ERROR: Neither cached ${BMTRAIN_TAR} nor source ${BMTRAIN_SRC_DIR} found on $(hostname)" >&2
  exit 1
fi

check_env

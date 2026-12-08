#!/usr/bin/env bash
# Sync FM_9G code (including multi_node scripts/configs) and runtime ckpt/data from n137 -> n145
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_2node.sh"

ssh -o BatchMode=yes "root@${NODE1_HOST}" "
  mkdir -p ${FM9G_ROOT} ${RUNTIME_2NODE_DIR}/{ckpt,data,models,output/checkpoints,output/logs,output/tensorboard}
"

# Sync FM_9G code & multi_node configs/scripts (excluding single-node runtime data/symlinks)
rsync -av \
  --exclude='__pycache__/' \
  --exclude='data_test/' \
  --exclude='apps/fm9g_7b/data/' \
  --exclude='apps/fm9g_7b/ckpt' \
  --exclude='apps/fm9g_7b/9g_models' \
  "${FM9G_ROOT}/" "root@${NODE1_HOST}:${FM9G_ROOT}/"

# Sync lightweight 2-node tokenizer & indexed dataset (models/7b.pt is broadcast by rank 0 over IB)
rsync -av --delete "${RUNTIME_2NODE_DIR}/ckpt/" "root@${NODE1_HOST}:${RUNTIME_2NODE_DIR}/ckpt/"
rsync -av --delete "${RUNTIME_2NODE_DIR}/data/" "root@${NODE1_HOST}:${RUNTIME_2NODE_DIR}/data/"

echo "==> Synced ${FM9G_ROOT} and ${RUNTIME_2NODE_DIR}/{ckpt,data} -> root@${NODE1_HOST}"

#!/usr/bin/env bash
# Stop 2-node training processes cleanly on both 10.31.10.137 and 10.31.10.145
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_2node.sh"

echo "==> Stopping Node 0 (${NODE0_HOST}) training processes inside ${CONTAINER_2NODE}..."
docker exec "${CONTAINER_2NODE}" bash -lc 'pkill -9 -f "[f]inetune_dragonfly.py" 2>/dev/null || true; pkill -9 -f "[t]est_nccl_2node.py" 2>/dev/null || true; pkill -9 -f "[t]orchrun" 2>/dev/null || true'

echo "==> Stopping Node 1 (${NODE1_HOST}) training processes inside ${CONTAINER_2NODE}..."
ssh -o BatchMode=yes "root@${NODE1_HOST}" "nerdctl -n default exec ${CONTAINER_2NODE} bash -lc 'pkill -9 -f \"[f]inetune_dragonfly.py\" 2>/dev/null || true; pkill -9 -f \"[t]est_nccl_2node.py\" 2>/dev/null || true; pkill -9 -f \"[t]orchrun\" 2>/dev/null || true'"

sleep 2
echo "==> Node 0 (${NODE0_HOST}) GPU processes:"
ixsmi | tail -n 8
echo "==> Node 1 (${NODE1_HOST}) GPU processes:"
ssh -o BatchMode=yes "root@${NODE1_HOST}" "LD_LIBRARY_PATH=/usr/local/corex/lib:/usr/local/corex/lib64 /usr/local/corex/bin/ixsmi | tail -n 8"

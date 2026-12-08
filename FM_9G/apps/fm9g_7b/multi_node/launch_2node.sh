#!/usr/bin/env bash
# One-command 2-node launcher (run on Node 0 / 10.31.10.137 host).
# Launches Node 1 (10.31.10.145) via SSH + nerdctl, and Node 0 (10.31.10.137) via docker.
#
# Examples:
#   bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/launch_2node.sh
#   bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/launch_2node.sh --train_iters 100 --save_iters 100 --lr 1e-4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_2node.sh"

LOG_TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RUNTIME_2NODE_DIR}/output/logs"
NODE0_LOG="${RUNTIME_2NODE_DIR}/output/logs/node0_137_${LOG_TS}.log"
NODE1_LOG="${RUNTIME_2NODE_DIR}/output/logs/node1_145_${LOG_TS}.log"

FWD_ARGS=""
for a in "$@"; do
  FWD_ARGS+=" $(printf '%q' "$a")"
done

echo "==> Checking containers on both nodes..."
docker inspect -f '{{.State.Running}}' "${CONTAINER_2NODE}" | grep -q true || {
  echo "ERROR: Container ${CONTAINER_2NODE} is not running on ${NODE0_HOST}" >&2; exit 1;
}
ssh -o BatchMode=yes "root@${NODE1_HOST}" "nerdctl -n default inspect -f '{{.State.Running}}' ${CONTAINER_2NODE}" | grep -q true || {
  echo "ERROR: Container ${CONTAINER_2NODE} is not running on ${NODE1_HOST}" >&2; exit 1;
}

echo "==> Starting Node 1 (${NODE1_HOST}, rank=1, iface=${NODE1_IFACE}) -> ${NODE1_LOG}"
ssh -o BatchMode=yes "root@${NODE1_HOST}" "
  mkdir -p ${RUNTIME_2NODE_DIR}/output/logs
  nohup nerdctl -n default exec ${CONTAINER_2NODE} bash -lc 'bash ${MULTI_NODE_DIR}/scripts/run_node1_145.sh${FWD_ARGS}' \
    > ${NODE1_LOG} 2>&1 < /dev/null &
  echo \$! > ${RUNTIME_2NODE_DIR}/output/logs/node1_145.pid
"

sleep 2

echo "==> Starting Node 0 (${NODE0_HOST}, rank=0, iface=${NODE0_IFACE}) -> ${NODE0_LOG}"
docker exec "${CONTAINER_2NODE}" bash -lc "bash ${MULTI_NODE_DIR}/scripts/run_node0_137.sh${FWD_ARGS}" \
  2>&1 | tee "${NODE0_LOG}"
STATUS="${PIPESTATUS[0]}"

echo "==> Node 0 exited with code ${STATUS}."
echo "    Node 0 log: ${NODE0_LOG}"
echo "    Node 1 log (on ${NODE1_HOST}): ${NODE1_LOG}"
exit "${STATUS}"

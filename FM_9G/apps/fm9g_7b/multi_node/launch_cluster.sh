#!/usr/bin/env bash
# ONE-COMMAND N-node distributed training launcher (supports 2, 4, 8, ... nodes).
# Reads nodes from hosts.txt, auto-detects shared vs local storage (SHARED_FS=auto|0|1),
# launches workers 1..N-1 in parallel via SSH, and streams Node 0 output.
#
# Examples:
#   bash launch_cluster.sh
#   bash launch_cluster.sh --hostfile hosts_8node.txt --train_iters 500 --save_iters 100
#   bash launch_cluster.sh --shared_fs 1 --comm_mode ib --lr 1e-4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

# Extract launcher-level flags while forwarding all training args to run_node.sh
TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) HOSTFILE="$2"; shift 2 ;;
    --shared_fs) SHARED_FS="$2"; shift 2 ;;
    --master_port) MASTER_PORT="$2"; TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
    --comm_mode) COMM_MODE="$2"; TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
    *) TRAIN_ARGS+=("$1"); shift ;;
  esac
done

load_hosts "${HOSTFILE}"
detect_shared_fs

LOG_TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RUNTIME_DIR}/output/logs"
mkdir -p "${LOG_DIR}"

FWD_ARGS=""
for a in "${TRAIN_ARGS[@]}"; do
  FWD_ARGS+=" $(printf '%q' "$a")"
done

echo "================================================================================"
echo " Launching ${NNODES}-Node FM9G-7B Training"
echo " Master      : ${MASTER_ADDR}:${MASTER_PORT}"
echo " Hosts       : ${HOSTS[*]}"
echo " Storage     : SHARED_FS=${RESOLVED_SHARED_FS} (FM9G_LOCAL_FS=${FM9G_LOCAL_FS}) | RUNTIME_DIR=${RUNTIME_DIR}"
echo " Comm        : COMM_MODE=${COMM_MODE} | IB_HCA=${IB_HCA}"
echo " Container   : ${CONTAINER_NAME}"
echo "================================================================================"

echo "==> Checking containers on all ${NNODES} node(s)..."
pids=()
for idx in "${!HOSTS[@]}"; do
  h="${HOSTS[$idx]}"
  (
    run_on_host "${h}" "
      if command -v docker >/dev/null 2>&1; then
        docker inspect -f '{{.State.Running}}' '${CONTAINER_NAME}' | grep -q true
      elif command -v nerdctl >/dev/null 2>&1; then
        nerdctl -n default inspect -f '{{.State.Running}}' '${CONTAINER_NAME}' | grep -q true
      else
        exit 1
      fi
    " || { echo "ERROR: Container '${CONTAINER_NAME}' is not running on ${h}. Run setup_cluster.sh first." >&2; exit 1; }
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "${pid}"; done

# Launch worker nodes 1..NNODES-1 in parallel
if [[ "${NNODES}" -gt 1 ]]; then
  echo "==> Starting $((NNODES - 1)) worker node(s)..."
  pids=()
  for ((idx=1; idx<NNODES; idx++)); do
    h="${HOSTS[$idx]}"
    iface="${HOST_IFACES[$idx]}"
    wlog="${LOG_DIR}/node${idx}_${h}_${LOG_TS}.log"
    inner_cmd="export NODE_RANK=${idx} NNODES=${NNODES} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT} NODE_IP=${h} IFACE=${iface} FM9G_LOCAL_FS=${FM9G_LOCAL_FS} RUNTIME_DIR=${RUNTIME_DIR} COMM_MODE=${COMM_MODE} IB_HCA=${IB_HCA} GPUS_PER_NODE=${GPUS_PER_NODE}; bash ${MULTI_NODE_DIR}/scripts/run_node.sh${FWD_ARGS}"
    (
      run_on_host "${h}" "
        mkdir -p '${LOG_DIR}'
        nohup bash -lc $(printf '%q' "$(container_exec_snippet "${CONTAINER_NAME}" "${inner_cmd}")") \
          > '${wlog}' 2>&1 < /dev/null &
        echo \$! > '${LOG_DIR}/node${idx}_${h}.pid'
      "
      echo "    [Node ${idx}] ${h} -> ${wlog}"
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
  sleep 2
fi

# Launch Node 0 in foreground and stream output
NODE0_HOST="${HOSTS[0]}"
NODE0_IFACE="${HOST_IFACES[0]}"
NODE0_LOG="${LOG_DIR}/node0_${NODE0_HOST}_${LOG_TS}.log"
inner0="export NODE_RANK=0 NNODES=${NNODES} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT} NODE_IP=${NODE0_HOST} IFACE=${NODE0_IFACE} FM9G_LOCAL_FS=${FM9G_LOCAL_FS} RUNTIME_DIR=${RUNTIME_DIR} COMM_MODE=${COMM_MODE} IB_HCA=${IB_HCA} GPUS_PER_NODE=${GPUS_PER_NODE}; bash ${MULTI_NODE_DIR}/scripts/run_node.sh${FWD_ARGS}"

echo "==> Starting Node 0 (${NODE0_HOST}) -> ${NODE0_LOG}"
run_on_host "${NODE0_HOST}" "$(container_exec_snippet "${CONTAINER_NAME}" "${inner0}")" \
  2>&1 | tee "${NODE0_LOG}"
STATUS="${PIPESTATUS[0]}"

echo "==> Node 0 exited with code ${STATUS}. Logs under ${LOG_DIR}/ (*_${LOG_TS}.log)"
exit "${STATUS}"

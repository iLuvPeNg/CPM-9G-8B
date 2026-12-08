#!/usr/bin/env bash
# Run N-node x M-GPU BMTrain + IB/NCCL smoke test across all nodes in hosts.txt.
# Usage:
#   bash test_cluster.sh [--hostfile hosts.txt] [--comm_mode ib|tcp] [--master_port 29810]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

TEST_PORT=$((MASTER_PORT + 10))
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) HOSTFILE="$2"; shift 2 ;;
    --comm_mode) COMM_MODE="$2"; shift 2 ;;
    --master_port) TEST_PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

load_hosts "${HOSTFILE}"
LOG_DIR="${RUNTIME_DIR}/output/logs"
mkdir -p "${LOG_DIR}"

build_node_test_cmd() {
  local node_rank="$1"
  local node_ip="$2"
  local iface_override="$3"
  cat <<EOF
set -euo pipefail
export LD_LIBRARY_PATH="/usr/local/corex/lib64:/usr/local/corex/lib:\${LD_LIBRARY_PATH:-}"
IFACE="${iface_override}"
if [[ -z "\${IFACE}" ]]; then
  IFACE="\$(python3 "${MULTI_NODE_DIR}/scripts/detect_net.py" --mode iface --ip "${node_ip}" --master "${MASTER_ADDR}")"
fi
export NCCL_SOCKET_IFNAME="\${IFACE}"
export GLOO_SOCKET_IFNAME="\${IFACE}"
if [[ "${COMM_MODE}" == "ib" ]]; then
  HCAS="${IB_HCA}"
  if [[ "\${HCAS}" == "auto" ]]; then
    HCAS="\$(python3 "${MULTI_NODE_DIR}/scripts/detect_net.py" --mode hca)"
  fi
  if [[ -n "\${HCAS}" ]]; then
    export NCCL_IB_DISABLE=0 NCCL_IB_HCA="\${HCAS}"
  else
    export NCCL_IB_DISABLE=1
  fi
else
  export NCCL_IB_DISABLE=1
fi
NPROC="${GPUS_PER_NODE}"
if [[ "\${NPROC}" == "auto" ]]; then
  NPROC="\$(ixsmi --query-gpu=gpu_name --format=csv,noheader | wc -l)"
fi
echo "[Node ${node_rank} \$(hostname)] iface=\${IFACE} ib_disable=\${NCCL_IB_DISABLE} ib_hca=\${NCCL_IB_HCA:-none} nproc=\${NPROC}"
exec torchrun --nnodes="${NNODES}" --nproc_per_node="\${NPROC}" --node_rank="${node_rank}" \
  --master_addr="${MASTER_ADDR}" --master_port="${TEST_PORT}" \
  "${MULTI_NODE_DIR}/test_nccl_cluster.py"
EOF
}

echo "==> Starting ${NNODES}-node smoke test (master=${MASTER_ADDR}:${TEST_PORT}, comm=${COMM_MODE})..."
for ((idx=1; idx<NNODES; idx++)); do
  h="${HOSTS[$idx]}"
  inner="$(build_node_test_cmd "${idx}" "${h}" "${HOST_IFACES[$idx]}")"
  run_on_host "${h}" "
    mkdir -p '${LOG_DIR}'
    nohup bash -lc $(printf '%q' "$(container_exec_snippet "${CONTAINER_NAME}" "${inner}")") \
      > '${LOG_DIR}/smoke_node${idx}_${h}.log' 2>&1 < /dev/null &
  "
done

sleep 1
inner0="$(build_node_test_cmd "0" "${HOSTS[0]}" "${HOST_IFACES[0]}")"
set +e
run_on_host "${HOSTS[0]}" "$(container_exec_snippet "${CONTAINER_NAME}" "${inner0}")" \
  2>&1 | tee "${LOG_DIR}/smoke_node0_${HOSTS[0]}.log"
STATUS="${PIPESTATUS[0]}"
set -e

sleep 1
echo "==> Worker summaries:"
for ((idx=1; idx<NNODES; idx++)); do
  h="${HOSTS[$idx]}"
  echo "--- Node ${idx} (${h}) ---"
  run_on_host "${h}" "grep -E '\[Node |SMOKE OK|BENCH|Error|Traceback|AssertionError' '${LOG_DIR}/smoke_node${idx}_${h}.log' || tail -n 15 '${LOG_DIR}/smoke_node${idx}_${h}.log'"
done

if [[ "${STATUS}" -ne 0 ]]; then
  echo "ERROR: Smoke test failed on Node 0 (exit code ${STATUS}). Check ${LOG_DIR}/smoke_node*.log" >&2
  exit "${STATUS}"
fi
echo "==> ${NNODES}-node smoke test PASSED!"

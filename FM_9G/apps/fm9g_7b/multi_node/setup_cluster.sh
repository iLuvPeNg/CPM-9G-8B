#!/usr/bin/env bash
# ONE-COMMAND N-node cluster bootstrap (2, 4, 8, ... nodes; shared or local storage; docker or nerdctl).
# Steps:
#   1. Auto-detects host list (hosts.txt) & storage mode (SHARED_FS=auto|0|1)
#   2. Prepares Node 0 container & pre-caches compiled CoreX BMTrain package for instant install on workers
#   3. Syncs FM_9G code, multi_node configs/scripts, ckpt, data, and BMTrain cache to all worker nodes in parallel
#   4. Creates host-network containers & installs matching Python/CoreX/flash_attn/BMTrain stack on ALL nodes in parallel
#   5. Runs N-node IB/NCCL + BMTrain smoke test (unless --skip-test is passed)
#
# Usage:
#   bash setup_cluster.sh [--hostfile hosts.txt] [--shared_fs auto|0|1] [--recreate] [--skip-test]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

SKIP_TEST=0
RECREATE="${RECREATE:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) HOSTFILE="$2"; shift 2 ;;
    --shared_fs) SHARED_FS="$2"; shift 2 ;;
    --recreate) RECREATE=1; shift ;;
    --skip-test) SKIP_TEST=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

export HOSTFILE SHARED_FS RECREATE
load_hosts "${HOSTFILE}"
detect_shared_fs

echo "================================================================================"
echo " Cluster Setup: NNODES=${NNODES} | MASTER=${MASTER_ADDR} | SHARED_FS=${RESOLVED_SHARED_FS}"
echo " Hosts: ${HOSTS[*]}"
echo " Container: ${CONTAINER_NAME} | Runtime dir: ${RUNTIME_DIR}"
echo "================================================================================"

mkdir -p "${RUNTIME_DIR}"/{ckpt,data,models,.pkg_cache,output/checkpoints,output/logs,output/tensorboard}

# Step 1: Ensure Node 0 container & env are ready first (so we can cache compiled BMTrain for all workers!)
echo "==> [Step 1/4] Preparing Node 0 (${HOSTS[0]})..."
run_on_host "${HOSTS[0]}" "
  export RUNTIME_DIR='${RUNTIME_DIR}' CONTAINER_NAME='${CONTAINER_NAME}' RECREATE='${RECREATE}' EXTRA_MOUNTS='${EXTRA_MOUNTS}' IMAGE='${IMAGE:-}'
  bash '${MULTI_NODE_DIR}/prepare_container.sh' '${CONTAINER_NAME}'
"
run_on_host "${HOSTS[0]}" "$(container_exec_snippet "${CONTAINER_NAME}" "
  export RUNTIME_DIR='${RUNTIME_DIR}' BMTRAIN_SRC_DIR='${BMTRAIN_SRC_DIR}'
  bash '${MULTI_NODE_DIR}/install_env_in_container.sh'
  if [[ ! -f '${RUNTIME_DIR}/.pkg_cache/bmtrain_corex.tar.gz' ]]; then
    mkdir -p '${RUNTIME_DIR}/.pkg_cache'
    (cd /usr/local/lib/python3.12/dist-packages && tar -czf '${RUNTIME_DIR}/.pkg_cache/bmtrain_corex.tar.gz' bmtrain*)
  fi
")"

# Step 2: Sync code, configs, ckpt, data, and BMTrain cache to all worker nodes (skipped automatically on shared FS)
echo "==> [Step 2/4] Syncing workspace across cluster..."
bash "${MULTI_NODE_DIR}/sync_cluster.sh" --hostfile "${HOSTFILE}" --shared_fs "${RESOLVED_SHARED_FS}"

# Step 3: Prepare containers & Python/CoreX env on all worker nodes (1..NNODES-1) in parallel
if [[ "${NNODES}" -gt 1 ]]; then
  echo "==> [Step 3/4] Preparing containers & environment on $((NNODES - 1)) worker node(s) in parallel..."
  pids=()
  for ((idx=1; idx<NNODES; idx++)); do
    h="${HOSTS[$idx]}"
    (
      run_on_host "${h}" "
        export PATH=\$PATH:/usr/local/bin:/usr/local/corex/bin:/sbin:/usr/sbin
        export RUNTIME_DIR='${RUNTIME_DIR}' CONTAINER_NAME='${CONTAINER_NAME}' RECREATE='${RECREATE}' EXTRA_MOUNTS='${EXTRA_MOUNTS}' IMAGE='${IMAGE:-}'
        bash '${MULTI_NODE_DIR}/prepare_container.sh' '${CONTAINER_NAME}'
      "
      run_on_host "${h}" "$(container_exec_snippet "${CONTAINER_NAME}" "
        export RUNTIME_DIR='${RUNTIME_DIR}' BMTRAIN_SRC_DIR='${BMTRAIN_SRC_DIR}'
        bash '${MULTI_NODE_DIR}/install_env_in_container.sh'
      ")"
      echo "    [OK] Node ${idx} (${h}) ready."
    ) &
    pids+=($!)
  done

  failed=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || failed=1
  done
  if [[ "${failed}" -ne 0 ]]; then
    echo "ERROR: One or more worker setups failed!" >&2
    exit 1
  fi
else
  echo "==> [Step 3/4] Single node in hostfile, skipping worker setup."
fi

# Step 4: Run N-node IB/NCCL + BMTrain smoke test
if [[ "${SKIP_TEST}" == "0" ]]; then
  echo "==> [Step 4/4] Running ${NNODES}-node BMTrain + NCCL/IB smoke test..."
  bash "${MULTI_NODE_DIR}/test_cluster.sh" --hostfile "${HOSTFILE}"
else
  echo "==> [Step 4/4] --skip-test specified, skipping smoke test."
fi

echo "==> Cluster setup complete! Launch training with:"
echo "    bash ${MULTI_NODE_DIR}/launch_cluster.sh --hostfile ${HOSTFILE}"

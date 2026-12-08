#!/usr/bin/env bash
# Sync FM_9G code (including multi_node/) and runtime ckpt/data/.pkg_cache across all nodes in hosts.txt.
# Automatically skips rsync when SHARED_FS=1 (or auto-detected shared NFS/Lustre).
#
# Usage:
#   bash sync_cluster.sh [--hostfile path/to/hosts.txt] [--shared_fs auto|0|1]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) HOSTFILE="$2"; shift 2 ;;
    --shared_fs) SHARED_FS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

load_hosts "${HOSTFILE}"
detect_shared_fs

echo "==> Cluster: NNODES=${NNODES}, MASTER=${MASTER_ADDR}, SHARED_FS=${RESOLVED_SHARED_FS} (FM9G_LOCAL_FS=${FM9G_LOCAL_FS})"

# Separately check if FM9G_ROOT (code dir) is also shared across nodes (handles hybrid case: NFS data + local code)
CODE_IS_SHARED=0
if [[ "${NNODES}" -le 1 ]]; then
  CODE_IS_SHARED=1
else
  code_probe="${FM9G_ROOT}/.code_fs_probe_$$_$(date +%s)"
  touch "${code_probe}"
  if run_on_host "${HOSTS[1]}" "test -f '${code_probe}'" >/dev/null 2>&1; then
    CODE_IS_SHARED=1
  fi
  rm -f "${code_probe}"
fi

if [[ "${RESOLVED_SHARED_FS}" == "1" && "${CODE_IS_SHARED}" == "1" ]]; then
  echo "==> Both code (${FM9G_ROOT}) and runtime (${RUNTIME_DIR}) are on shared storage; skipping rsync."
  mkdir -p "${RUNTIME_DIR}"/{ckpt,data,models,.pkg_cache,output/checkpoints,output/logs,output/tensorboard}
  exit 0
fi

# Sync all non-local nodes in parallel (scales cleanly to 8/16+ nodes)
pids=()
hosts_synced=()
for idx in "${!HOSTS[@]}"; do
  h="${HOSTS[$idx]}"
  if is_local_host "${h}"; then
    continue
  fi
  hosts_synced+=("${h}")
  (
    # shellcheck disable=SC2086
    ssh ${SSH_OPTS} "${SSH_USER}@${h}" "
      mkdir -p ${FM9G_ROOT} ${RUNTIME_DIR}/{ckpt,data,models,.pkg_cache,output/checkpoints,output/logs,output/tensorboard}
    "
    if [[ "${CODE_IS_SHARED}" == "0" ]]; then
      rsync -az -e "ssh ${SSH_OPTS}" \
        --exclude='__pycache__/' \
        --exclude='data_test/' \
        --exclude='apps/fm9g_7b/data/' \
        --exclude='apps/fm9g_7b/ckpt' \
        --exclude='apps/fm9g_7b/9g_models' \
        "${FM9G_ROOT}/" "${SSH_USER}@${h}:${FM9G_ROOT}/"
      # Keep multi_node/ strictly mirrored so removed legacy files do not linger
      rsync -az --delete -e "ssh ${SSH_OPTS}" \
        --exclude='__pycache__/' \
        "${MULTI_NODE_DIR}/" "${SSH_USER}@${h}:${MULTI_NODE_DIR}/"
    fi
    if [[ "${RESOLVED_SHARED_FS}" == "0" ]]; then
      if [[ -d "${RUNTIME_DIR}/ckpt" ]]; then
        rsync -az --delete -e "ssh ${SSH_OPTS}" "${RUNTIME_DIR}/ckpt/" "${SSH_USER}@${h}:${RUNTIME_DIR}/ckpt/"
      fi
      if [[ -d "${RUNTIME_DIR}/data" ]]; then
        rsync -az --delete -e "ssh ${SSH_OPTS}" "${RUNTIME_DIR}/data/" "${SSH_USER}@${h}:${RUNTIME_DIR}/data/"
      fi
      if [[ -d "${RUNTIME_DIR}/.pkg_cache" ]]; then
        rsync -az -e "ssh ${SSH_OPTS}" "${RUNTIME_DIR}/.pkg_cache/" "${SSH_USER}@${h}:${RUNTIME_DIR}/.pkg_cache/"
      fi
    fi
    echo "    [OK] synced -> ${h} (code_shared=${CODE_IS_SHARED}, runtime_shared=${RESOLVED_SHARED_FS})"
  ) &
  pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done

if [[ "${failed}" -ne 0 ]]; then
  echo "ERROR: One or more node syncs failed!" >&2
  exit 1
fi
echo "==> Synced ${#hosts_synced[@]} remote node(s) successfully."

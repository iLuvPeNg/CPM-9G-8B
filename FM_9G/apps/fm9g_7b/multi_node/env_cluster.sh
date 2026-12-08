#!/usr/bin/env bash
# Generalized N-node cluster configuration & helper library.
# Works for any node count (2/4/8/...), any IPs (via hosts.txt), and both shared (NFS/Lustre)
# and non-shared local NVMe storage (SHARED_FS=auto|0|1).

export MULTI_NODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FM9G_7B_DIR="$(cd "${MULTI_NODE_DIR}/.." && pwd)"
export FM9G_ROOT="$(cd "${MULTI_NODE_DIR}/../../.." && pwd)"

# Cluster hostfile (first line = node_rank 0 / MASTER_ADDR; NNODES = active line count)
export HOSTFILE="${HOSTFILE:-${MULTI_NODE_DIR}/hosts.txt}"

# SSH options (override SSH_USER / SSH_PORT / SSH_EXTRA_OPTS if needed)
export SSH_USER="${SSH_USER:-root}"
export SSH_PORT="${SSH_PORT:-22}"
export SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p ${SSH_PORT} ${SSH_EXTRA_OPTS:-}"

# Runtime data/ckpt/models/output root (kept outside git repo; can point to NFS e.g. /mnt/nfs/fm9g)
export RUNTIME_DIR="${RUNTIME_DIR:-/data1/pfl/work_2node}"
export BMTRAIN_SRC_DIR="${BMTRAIN_SRC_DIR:-/data1/pfl/work/BMTrain}"

# Storage mode:
#   auto : auto-detect whether RUNTIME_DIR is shared across nodes (probe file check)
#   1    : shared storage (NFS / GPFS / Lustre) -> skip rsync, FM9G_LOCAL_FS=0
#   0    : non-shared local NVMe                -> sync code/ckpt/data, FM9G_LOCAL_FS=1
export SHARED_FS="${SHARED_FS:-auto}"

# Dedicated multi-node container name & mount specs
export CONTAINER_NAME="${CONTAINER_NAME:-pfl-9g-train-2node}"
# Comma-separated extra host:container mounts (e.g. "/mnt/nfs:/mnt/nfs,/data2:/data2")
export EXTRA_MOUNTS="${EXTRA_MOUNTS:-}"

# GPUs per node ("auto" detects via ixsmi inside each node, or set integer e.g. 8 / 16)
export GPUS_PER_NODE="${GPUS_PER_NODE:-auto}"
export MASTER_PORT="${MASTER_PORT:-29800}"

# Inter-node communication:
#   COMM_MODE=ib  + IB_HCA=auto : auto-detect active InfiniBand HCAs (e.g. mlx5_0 or mlx5_0,mlx5_1)
#   COMM_MODE=tcp               : force Ethernet TCP (NCCL_IB_DISABLE=1)
export COMM_MODE="${COMM_MODE:-ib}"
export IB_HCA="${IB_HCA:-auto}"

# Dedicated multi-node configs (isolated from single-node *_configs/)
export MODEL_CONFIG_MULTI="${MODEL_CONFIG_MULTI:-${MULTI_NODE_DIR}/configs/model_7b_multi.json}"
export TRAIN_CONFIG_MULTI="${TRAIN_CONFIG_MULTI:-${MULTI_NODE_DIR}/configs/train_7b_multi.json}"
export DATASET_CONFIG_MULTI="${DATASET_CONFIG_MULTI:-${MULTI_NODE_DIR}/configs/dataset_multi.json}"
export TOKENIZER_PATH_MULTI="${TOKENIZER_PATH_MULTI:-${RUNTIME_DIR}/ckpt}"
export PRETRAINED_MODEL_MULTI="${PRETRAINED_MODEL_MULTI:-${RUNTIME_DIR}/models/7b.pt}"

# ---- Helper Functions ----

load_hosts() {
  local hf="${1:-${HOSTFILE}}"
  if [[ ! -f "${hf}" ]]; then
    echo "ERROR: hostfile not found: ${hf}" >&2
    exit 1
  fi
  HOSTS=()
  HOST_IFACES=()
  local line h iface
  while IFS= read -r line || [[ -n "${line}" ]]; do
    # Strip comments and leading/trailing whitespace
    line="${line%%#*}"
    line="$(echo "${line}" | awk '{$1=$1; print}')"
    [[ -z "${line}" ]] && continue
    h="$(echo "${line}" | awk '{print $1}')"
    iface="$(echo "${line}" | awk '{print $2}')"
    HOSTS+=("${h}")
    HOST_IFACES+=("${iface}")
  done < "${hf}"

  if [[ ${#HOSTS[@]} -eq 0 ]]; then
    echo "ERROR: hostfile ${hf} contains no active hosts" >&2
    exit 1
  fi

  export NNODES="${#HOSTS[@]}"
  export MASTER_ADDR="${MASTER_ADDR:-${HOSTS[0]}}"
}

is_local_host() {
  local target="$1"
  [[ "${target}" == "localhost" || "${target}" == "127.0.0.1" ]] && return 0
  local ips
  ips=" $(hostname -I 2>/dev/null || true) $(hostname 2>/dev/null || true) "
  [[ "${ips}" == *" ${target} "* ]]
}

# Shell snippet that runs a command inside the node's container regardless of docker vs nerdctl
container_exec_snippet() {
  local cname="$1"
  local inner_cmd="$2"
  cat <<EOF
if command -v docker >/dev/null 2>&1; then
  docker exec ${cname} bash -lc $(printf '%q' "${inner_cmd}")
elif command -v nerdctl >/dev/null 2>&1; then
  nerdctl -n default exec ${cname} bash -lc $(printf '%q' "${inner_cmd}")
else
  echo "ERROR: neither docker nor nerdctl found on \$(hostname)" >&2
  exit 1
fi
EOF
}

run_on_host() {
  local host="$1"
  local cmd="$2"
  if is_local_host "${host}"; then
    bash -lc "${cmd}"
  else
    # shellcheck disable=SC2086
    ssh ${SSH_OPTS} "${SSH_USER}@${host}" "${cmd}"
  fi
}

detect_shared_fs() {
  if [[ "${SHARED_FS}" == "1" || "${SHARED_FS}" == "true" ]]; then
    export RESOLVED_SHARED_FS=1
    export FM9G_LOCAL_FS=0
    return 0
  elif [[ "${SHARED_FS}" == "0" || "${SHARED_FS}" == "false" ]]; then
    export RESOLVED_SHARED_FS=0
    export FM9G_LOCAL_FS=1
    return 0
  fi

  if [[ "${NNODES}" -le 1 ]]; then
    export RESOLVED_SHARED_FS=1
    export FM9G_LOCAL_FS=0
    return 0
  fi

  local probe_file="${RUNTIME_DIR}/.shared_fs_probe_$$_$(date +%s)"
  mkdir -p "${RUNTIME_DIR}"
  echo "probe" > "${probe_file}"
  local seen=0
  if run_on_host "${HOSTS[1]}" "test -f '${probe_file}'" >/dev/null 2>&1; then
    seen=1
  fi
  rm -f "${probe_file}"

  if [[ "${seen}" == "1" ]]; then
    export RESOLVED_SHARED_FS=1
    export FM9G_LOCAL_FS=0
  else
    export RESOLVED_SHARED_FS=0
    export FM9G_LOCAL_FS=1
  fi
}

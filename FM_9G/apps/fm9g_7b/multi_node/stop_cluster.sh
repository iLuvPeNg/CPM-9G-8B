#!/usr/bin/env bash
# ONE-COMMAND stop across all nodes in hosts.txt and display GPU process status.
# Usage:
#   bash stop_cluster.sh [--hostfile hosts.txt]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hostfile) HOSTFILE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

load_hosts "${HOSTFILE}"

echo "==> Stopping training processes on all ${NNODES} node(s) in parallel..."
pids=()
for idx in "${!HOSTS[@]}"; do
  h="${HOSTS[$idx]}"
  (
    run_on_host "${h}" "$(container_exec_snippet "${CONTAINER_NAME}" '
      pkill -9 -f "[f]inetune_dragonfly.py" 2>/dev/null || true
      pkill -9 -f "[t]est_nccl_cluster.py" 2>/dev/null || true
      pkill -9 -f "[t]orchrun" 2>/dev/null || true
    ')" 2>/dev/null || true
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "${pid}" || true; done

sleep 2
for idx in "${!HOSTS[@]}"; do
  h="${HOSTS[$idx]}"
  echo "==> [Node ${idx}] ${h} GPU processes:"
  run_on_host "${h}" "LD_LIBRARY_PATH=/usr/local/corex/lib:/usr/local/corex/lib64 /usr/local/corex/bin/ixsmi | tail -n 6" || true
done

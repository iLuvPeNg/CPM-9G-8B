#!/usr/bin/env bash
# Dedicated Node 1 (10.31.10.145 / n145) launch script (runs inside pfl-9g-train-2node)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env_2node.sh"
export NODE_RANK=1
export IFACE="${NODE1_IFACE}"
exec bash "${SCRIPT_DIR}/run_node_common.sh" "$@"

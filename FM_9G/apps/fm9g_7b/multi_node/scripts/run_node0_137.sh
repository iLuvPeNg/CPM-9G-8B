#!/usr/bin/env bash
# Dedicated Node 0 (10.31.10.137 / n137) launch script (runs inside pfl-9g-train-2node)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env_2node.sh"
export NODE_RANK=0
export IFACE="${NODE0_IFACE}"
exec bash "${SCRIPT_DIR}/run_node_common.sh" "$@"

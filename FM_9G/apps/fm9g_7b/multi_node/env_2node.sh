#!/usr/bin/env bash
# Dedicated 2-node cluster configuration (coexists with single-node code in CPM-9G-8B,
# while keeping all configs, launch scripts, container, and runtime outputs separate).

export MULTI_NODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FM9G_7B_DIR="$(cd "${MULTI_NODE_DIR}/.." && pwd)"
export FM9G_ROOT="$(cd "${MULTI_NODE_DIR}/../../.." && pwd)"

# Runtime data/ckpt/models/output root (kept outside git repo)
export RUNTIME_2NODE_DIR="${RUNTIME_2NODE_DIR:-/data1/pfl/work_2node}"

# Cluster topology
export NNODES="${NNODES:-2}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-16}"
export MASTER_ADDR="${MASTER_ADDR:-10.31.10.137}"
export MASTER_PORT="${MASTER_PORT:-29800}"

export NODE0_HOST="${NODE0_HOST:-10.31.10.137}"
export NODE1_HOST="${NODE1_HOST:-10.31.10.145}"
export NODE0_IFACE="${NODE0_IFACE:-ens1f0}"
export NODE1_IFACE="${NODE1_IFACE:-bond0}"

# Dedicated 2-node container name (separate from single-node pfl-9g-train)
export CONTAINER_2NODE="${CONTAINER_2NODE:-pfl-9g-train-2node}"

# Inter-node communication mode: "ib" (100Gb InfiniBand mlx5_0) or "tcp" (10GbE fallback)
export COMM_MODE="${COMM_MODE:-ib}"
export IB_HCA="${IB_HCA:-mlx5_0}"

# Non-shared local NVMe /data1 across nodes
export FM9G_LOCAL_FS="${FM9G_LOCAL_FS:-1}"

# Dedicated 2-node configs (never shared with single-node *_configs/)
export MODEL_CONFIG_2NODE="${MODEL_CONFIG_2NODE:-${MULTI_NODE_DIR}/configs/model_7b_2node.json}"
export TRAIN_CONFIG_2NODE="${TRAIN_CONFIG_2NODE:-${MULTI_NODE_DIR}/configs/train_7b_2node_32gpu.json}"
export DATASET_CONFIG_2NODE="${DATASET_CONFIG_2NODE:-${MULTI_NODE_DIR}/configs/dataset_2node.json}"
export TOKENIZER_PATH_2NODE="${TOKENIZER_PATH_2NODE:-${RUNTIME_2NODE_DIR}/ckpt}"
export PRETRAINED_MODEL_2NODE="${PRETRAINED_MODEL_2NODE:-${RUNTIME_2NODE_DIR}/models/7b.pt}"

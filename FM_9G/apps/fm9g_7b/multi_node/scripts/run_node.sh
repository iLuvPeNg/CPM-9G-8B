#!/usr/bin/env bash
# Universal node worker script executed INSIDE container on every node (node_rank 0..NNODES-1).
# Auto-detects network interface (IFACE), GPU count (GPUS_PER_NODE), and active InfiniBand HCAs (IB_HCA).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env_cluster.sh"

NODE_RANK="${NODE_RANK:?NODE_RANK must be set (0..NNODES-1)}"
NNODES="${NNODES:?NNODES must be set}"
MASTER_ADDR="${MASTER_ADDR:?MASTER_ADDR must be set}"
NODE_IP="${NODE_IP:-}"

# Auto-detect network interface if IFACE is not explicitly given (pure Python stdlib, no iproute2 needed)
detect_iface() {
  if [[ -n "${IFACE:-}" ]]; then
    echo "${IFACE}"
    return 0
  fi
  python3 "${SCRIPT_DIR}/detect_net.py" --mode iface --ip "${NODE_IP}" --master "${MASTER_ADDR}"
}

# Auto-detect active InfiniBand HCAs if IB_HCA=auto
detect_ib_hcas() {
  if [[ "${IB_HCA}" != "auto" ]]; then
    echo "${IB_HCA}"
    return 0
  fi
  python3 "${SCRIPT_DIR}/detect_net.py" --mode hca
}

RESOLVED_IFACE="$(detect_iface)"
if [[ -z "${RESOLVED_IFACE}" ]]; then
  echo "ERROR: Could not auto-detect network interface on $(hostname). Specify iface in hosts.txt or IFACE=..." >&2
  exit 1
fi

if [[ "${GPUS_PER_NODE}" == "auto" ]]; then
  DETECTED_GPUS="$(ixsmi --query-gpu=gpu_name --format=csv,noheader | wc -l)"
else
  DETECTED_GPUS="${GPUS_PER_NODE}"
fi

declare -A args
args["model_unique"]="7b_${NNODES}node_$((NNODES * DETECTED_GPUS))gpu"
args["pretrained_model"]="${PRETRAINED_MODEL_MULTI}"
args["tokenizer_path"]="${TOKENIZER_PATH_MULTI}"
args["model_config"]="${MODEL_CONFIG_MULTI}"
args["train_config"]="${TRAIN_CONFIG_MULTI}"
args["dataset_config"]="${DATASET_CONFIG_MULTI}"
args["n_gpus"]="${DETECTED_GPUS}"
args["nnodes"]="${NNODES}"
args["master_addr"]="${MASTER_ADDR}"
args["master_port"]="${MASTER_PORT}"
args["comm_mode"]="${COMM_MODE}"

args["resume_ckpt"]=""
args["flash"]="cuda"
args["batch_size"]="1"
args["max_length"]="4096"
args["save_iters"]="100"
args["train_iters"]="100"
args["dataloader"]="indexed"
args["save"]="True"
args["dataloader_num_threads"]="1"
args["dataloader_prefetch"]="1"
args["dataloader_prefetch_factor"]="1"
args["dataloader_num_workers"]="1"
args["lr"]="1e-4"
args["warmup_iters"]="15"
args["drop_iters"]="0.1"
args["load_grad"]="True"
args["grad_ckpt_num"]="160"
args["ignore_cuda_oom"]="1"
args["tensorboard_all_tasks"]="0"
args["stop_when_end"]="1"
args["only_run_dataloader"]="0"
args["eps"]="1e-6"
args["inspect_iters"]="100"
args["strict_state_dict"]="1"
args["only_load_model"]="0"
args["lr_scheduler"]="cosine"
args["resume_no_optimze"]="0"
args["tp_size"]="1"
args["parallel_load_datastate"]="8"
args["async_save"]="False"
args["load_dataloader_ckpt"]="1"
args["drop_begin"]="-1"
args["drop_rate"]="0.5"
args["use_checkpoint"]="0"

# Pass 1: parse CLI args (in case --train_config is overridden)
raw_args=("$@")
for ((i=0; i<${#raw_args[@]}; i++)); do
  arg="${raw_args[$i]}"
  if [[ "$arg" == --* ]]; then
    key="${arg:2}"
    if ((i+1 < ${#raw_args[@]})); then
      args["$key"]="${raw_args[$((i+1))]}"
      i=$((i+1))
    else
      args["$key"]=""
    fi
  fi
done

# Load defaults from multi-node train config JSON
while read -r key value; do
  [[ -n "$key" ]] && args["$key"]="$value"
done < <(python3 -c '
import json, sys
obj = json.load(open(sys.argv[1]))["pretrain"]
for k, v in obj.items():
    print(f"{k} {v}")
' "${args["train_config"]}")

# Pass 2: CLI overrides win over JSON config
for ((i=0; i<${#raw_args[@]}; i++)); do
  arg="${raw_args[$i]}"
  if [[ "$arg" == --* ]]; then
    key="${arg:2}"
    if ((i+1 < ${#raw_args[@]})); then
      args["$key"]="${raw_args[$((i+1))]}"
      i=$((i+1))
    else
      args["$key"]=""
    fi
  fi
done

# Network & NCCL/IB environment
export LD_LIBRARY_PATH="/usr/local/corex/lib64:/usr/local/corex/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NCCL_SOCKET_IFNAME="${RESOLVED_IFACE}"
export GLOO_SOCKET_IFNAME="${RESOLVED_IFACE}"
export FM9G_LOCAL_FS="${FM9G_LOCAL_FS:-1}"

if [[ "${args["comm_mode"]}" == "ib" ]]; then
  RESOLVED_HCAS="$(detect_ib_hcas)"
  if [[ -n "${RESOLVED_HCAS}" ]]; then
    export NCCL_IB_DISABLE=0
    export NCCL_IB_HCA="${RESOLVED_HCAS}"
  else
    echo "WARN: [$(hostname)] No ACTIVE InfiniBand HCA detected, falling back to TCP (NCCL_IB_DISABLE=1)" >&2
    export NCCL_IB_DISABLE=1
  fi
else
  export NCCL_IB_DISABLE=1
fi

MODEL_UNIQUE="${args["model_unique"]}"
SAVE_DIR="${RUNTIME_DIR}/output/checkpoints/${MODEL_UNIQUE}"
LOG_DIR="${RUNTIME_DIR}/output/logs/${MODEL_UNIQUE}"
TB_DIR="${RUNTIME_DIR}/output/tensorboard/${MODEL_UNIQUE}"
mkdir -p "${SAVE_DIR}" "${LOG_DIR}" "${TB_DIR}"

# Resolve __DATA_DIR__ and __MULTI_NODE_DIR__ placeholders in dataset config if present
RESOLVED_DATASET_CFG="${args["dataset_config"]}"
if grep -qE '__DATA_DIR__|__MULTI_NODE_DIR__' "${args["dataset_config"]}"; then
  RESOLVED_DATASET_CFG="${LOG_DIR}/dataset_resolved_rank${NODE_RANK}.json"
  python3 -c '
import sys
src, dst, data_dir, mn_dir = sys.argv[1:5]
txt = open(src).read().replace("__DATA_DIR__", data_dir).replace("__MULTI_NODE_DIR__", mn_dir)
open(dst, "w").write(txt)
' "${args["dataset_config"]}" "${RESOLVED_DATASET_CFG}" "${RUNTIME_DIR}/data" "${MULTI_NODE_DIR}"
fi

echo "========== MULTI-NODE WORKER (host=$(hostname), node_rank=${NODE_RANK}/${args["nnodes"]}) =========="
echo "n_gpus=${args["n_gpus"]} total_gpus=$((args["nnodes"] * args["n_gpus"])) master=${args["master_addr"]}:${args["master_port"]}"
echo "iface=${RESOLVED_IFACE} comm_mode=${args["comm_mode"]} NCCL_IB_DISABLE=${NCCL_IB_DISABLE} NCCL_IB_HCA=${NCCL_IB_HCA:-none}"
echo "FM9G_LOCAL_FS=${FM9G_LOCAL_FS} runtime_dir=${RUNTIME_DIR}"
echo "model_unique=${MODEL_UNIQUE} train_iters=${args["train_iters"]} save_iters=${args["save_iters"]} lr=${args["lr"]}"
echo "model_config=${args["model_config"]}"
echo "dataset_config=${RESOLVED_DATASET_CFG}"
echo "============================================================================================"

OPTS=()
OPTS+=(--model-config "${args["model_config"]}")
OPTS+=(--batch-size "${args["batch_size"]}")
OPTS+=(--train-iters "${args["train_iters"]}")
OPTS+=(--save-iters "${args["save_iters"]}")
OPTS+=(--save-name "fm9g_multi_checkpoint")
OPTS+=(--max-length "${args["max_length"]}")
OPTS+=(--lr "${args["lr"]}")
OPTS+=(--inspect-iters "${args["inspect_iters"]}")
OPTS+=(--warmup-iters "${args["warmup_iters"]}")
OPTS+=(--drop-iters "${args["drop_iters"]}")
OPTS+=(--lr_scheduler "${args["lr_scheduler"]}")
OPTS+=(--offload)
OPTS+=(--flash "${args["flash"]}")
OPTS+=(--tensorboard_all_tasks "${args["tensorboard_all_tasks"]}")
OPTS+=(--ignore_cuda_oom "${args["ignore_cuda_oom"]}")
OPTS+=(--stop_when_end "${args["stop_when_end"]}")
OPTS+=(--only_run_dataloader "${args["only_run_dataloader"]}")
OPTS+=(--eps "${args["eps"]}")
OPTS+=(--strict_state_dict "${args["strict_state_dict"]}")
OPTS+=(--only_load_model "${args["only_load_model"]}")
OPTS+=(--resume_no_optimze "${args["resume_no_optimze"]}")
OPTS+=(--tokenizer_path "${args["tokenizer_path"]}")
OPTS+=(--weight-decay 0.1)
OPTS+=(--tp-size "${args["tp_size"]}")
OPTS+=(--parallel_load_datastate "${args["parallel_load_datastate"]}")
OPTS+=(--load_dataloader_ckpt "${args["load_dataloader_ckpt"]}")
OPTS+=(--drop_begin "${args["drop_begin"]}")
OPTS+=(--drop_rate "${args["drop_rate"]}")
OPTS+=(--use_checkpoint "${args["use_checkpoint"]}")

if [[ "${args["load_grad"]}" == "True" ]]; then
  OPTS+=(--load-grad --grad-ckpt-num "${args["grad_ckpt_num"]}")
fi
if [[ "${args["async_save"]}" == "True" ]]; then
  OPTS+=(--async_save)
fi
if [[ "${args["dataloader"]}" == "indexed" ]]; then
  OPTS+=(--dataloader_num_threads "${args["dataloader_num_threads"]}")
  OPTS+=(--dataloader_prefetch "${args["dataloader_prefetch"]}")
  OPTS+=(--dataloader_num_workers "${args["dataloader_num_workers"]}")
  OPTS+=(--dataloader_prefetch_factor "${args["dataloader_prefetch_factor"]}")
fi
if [[ "${args["save"]}" == "True" ]]; then
  OPTS+=(--save "${SAVE_DIR}/" --save-model "${RUNTIME_DIR}/output/not_exist/${MODEL_UNIQUE}/")
fi

OPTS+=(--log-dir "${LOG_DIR}")
OPTS+=(--tensorboard "${TB_DIR}/")
OPTS+=(--dataset "${RESOLVED_DATASET_CFG}")

if [[ -n "${args["resume_ckpt"]}" ]]; then
  OPTS+=(--load "${SAVE_DIR}/${args["resume_ckpt"]}")
elif [[ -n "${args["pretrained_model"]}" ]]; then
  OPTS+=(--load "${args["pretrained_model"]}")
fi

cd "${FM9G_7B_DIR}"

exec torchrun \
  --nnodes="${args["nnodes"]}" \
  --nproc_per_node="${args["n_gpus"]}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${args["master_addr"]}" \
  --master_port="${args["master_port"]}" \
  finetune_dragonfly.py "${OPTS[@]}"

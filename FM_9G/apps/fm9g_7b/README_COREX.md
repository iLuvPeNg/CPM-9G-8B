# FM9G-7B CoreX 5.0.1（BI-V150）单机与双机训练部署文档

本文档记录在 **天数智芯 BI-V150 + CoreX 5.0.1** 环境下，从零部署并运行 **九格 7B（FM9G-7B / Dragonfly）** 单机（8/16 卡）与双机（2 × 16 = 32 卡，InfiniBand）BMTrain 训练的完整流程。

---

## 1. 硬件与基础软件环境

| 项目 | 配置 |
|---|---|
| 加速卡 | Iluvatar BI-V150（32 GB × 16 卡/节点） |
| 节点示例 | Node 0：`10.31.10.137`（`n137`，管理口 `ens1f0`，运行时 `docker`）<br>Node 1：`10.31.10.145`（`n145`，管理口 `bond0`，运行时 `nerdctl -n default`） |
| 跨机互联 | Mellanox ConnectX-6 100Gb InfiniBand（`mlx5_0`，`LinkUp / Active`） |
| 宿主机驱动 | CoreX 5.0.1（`/usr/local/corex`） |
| 基础镜像 | `registry.iluvatar.com.cn:10443/flagos/corex`（`sha256:61c7edd30785...`，Ubuntu 24.04 / Python 3.12 / PyTorch `2.13.0+corex.5.0.1`） |
| 存储说明 | 两机 `/data1` 为各自本地 NVMe 盘（**非共享 NFS**） |

---

## 2. 单机与双机目录隔离设计

单机与双机共用同一份 `CPM-9G-8B` 代码仓库，但 **容器、配置、启动脚本与训练输出完全分离、不共用**：

```text
/data1/pfl/
├── prepare_corex_container.sh                         # 单机容器脚本（bridge 网络，容器名 pfl-9g-train）
├── work/
│   ├── BMTrain/                                       # CoreX 5.0.1 适配后的 BMTrain 源码
│   ├── ckpt/9G7B_MHA/                                 # HF 格式原始 9G-7B 模型与分词器
│   ├── 9g_models/7b.pt                                # 转换后的 BMTrain BF16 权重（15 GB）
│   └── CPM-9G-8B/FM_9G/
│       ├── fm9g/utils/exporter.py                     # 含 CPU OOM 修复与 FM9G_LOCAL_FS=1 支持
│       └── apps/fm9g_7b/
│           ├── finetune_dragonfly.py                  # 训练主入口
│           ├── run_bmtrain.sh                         # 单机启动脚本
│           ├── model_configs/{7b,7b_16gpu}.json       # 单机模型配置
│           ├── train_configs/{7b,7b_16gpu}.json       # 单机训练配置
│           ├── dataset_configs/data_test.json         # 单机数据配置
│           └── multi_node/                            # 双机独立配置与脚本（与单机完全隔离）
│               ├── env_2node.sh                       # 集群拓扑、网卡、IB HCA、端口与路径配置
│               ├── prepare_container_2node.sh         # 双机 host 网络容器脚本（pfl-9g-train-2node）
│               ├── launch_2node.sh                    # 双机一键启动脚本（在 Node 0 执行）
│               ├── stop_2node.sh                      # 双机一键停止脚本
│               ├── sync_to_145.sh                     # 代码/配置/数据同步脚本（n137 -> n145）
│               ├── test_nccl_2node.py                 # 32 卡 BMTrain + IB 连通性与带宽冒烟测试
│               ├── configs/                           # 双机独立配置
│               │   ├── model_7b_2node.json
│               │   ├── train_7b_2node_32gpu.json
│               │   ├── dataset_2node.json
│               │   └── script_cpmc_2node.py
│               └── scripts/                           # 分节点 worker 启动脚本
│                   ├── run_node_common.sh
│                   ├── run_node0_137.sh
│                   └── run_node1_145.sh
└── work_2node/                                        # 双机运行时目录（置于 git 仓库外）
    ├── ckpt/                                          # 仅分词器文件（~5 MB，两机同步）
    ├── data/data_ralpaca_zh/                          # 索引数据集（~34 MB，两机同步）
    ├── models/                                        # Node 0 软链 7b.pt；Node 1 保持空目录即可
    └── output/{checkpoints,logs,tensorboard}/         # 双机训练产出与日志
```

---

## 3. 容器内基础依赖与 CoreX 适配（单/双机通用）

### 3.1 Python 依赖安装

在容器内执行（**务必固定 NumPy 1.x**，因为镜像内 PyTorch `2.13.0+corex.5.0.1` 基于 NumPy 1.x ABI 编译）：

```bash
apt-get update -qq && apt-get install -y -qq python3-tk unzip
ln -sfn /usr/bin/python3 /usr/bin/python

pip install --no-cache-dir \
  "numpy==1.26.4" \
  "setuptools==80.9.0" \
  "transformers==4.44.0" \
  "h5py<3.13" \
  "matplotlib<3.10" \
  "scipy<1.15" \
  "scikit-learn<1.6" \
  "pandas<2.3" \
  "pyarrow<18" \
  "datasets==4.0.0" \
  tensorboardX datamodel_code_generator jsonschema sentencepiece \
  decorator rich web.py gitpython einops pybind11 "delta-center-client==0.0.4"

# opendelta 依赖已废弃的 sklearn 包名，需 --no-deps 安装
pip install --no-cache-dir --no-deps opendelta
```

### 3.2 编译安装 CoreX 适配版 `BMTrain`

`/data1/pfl/work/BMTrain` 已包含以下 3 处 CoreX 5.0.1 适配（已提交到 `main` 分支）：
1. `CMakeLists.txt`：将目标 GPU 架构改为 `ivcore11`（`--cuda-gpu-arch=ivcore11`），修复 `${PYBIND11_CMAKE_DIR}` 断行。
2. `csrc/cuda/bfloat16.cuh`：移除 `CUDA_VERSION >= 11000` 限制（CoreX 5.0.1 报告 `CUDA_VERSION=10020` 但实际支持 `cuda_bf16.h`）。
3. `csrc/cuda/has_inf_nan.cu`：补充 `#include <algorithm>` 并改用 `std::min<int32_t>`。

> 说明：`BMTrain 1.0.1` 与 `FM_9G` 运行期均不引用 `cpm_kernels`，无需修改 `cpm_kernels` 仓库。

编译安装命令：

```bash
cd /data1/pfl/work/BMTrain
CUDA_HOME=/usr/local/corex \
NCCL_INCLUDE_DIR=/usr/local/corex/include \
NCCL_LIB_DIR=/usr/local/corex/lib64 \
pip install --no-deps --no-build-isolation .

# 校验 BF16 支持（应输出 1）
python -c "import bmtrain as bmt; print('bf16_supported:', bmt.C.is_bf16_supported())"
```

### 3.3 `flash_attn` 兼容层（封装 PyTorch 2.13 原生 `varlen_attn`）

`FM_9G` 的 `--flash cuda` 路径依赖 `flash_attn.flash_attn_varlen_func`。在容器内 `/usr/local/lib/python3.12/dist-packages/flash_attn/` 下放置兼容封装，将 `flash_attn_varlen_func` 转发至 `torch.nn.attention.varlen.varlen_attn`、`flash_attn_func` 转发至 `torch.nn.functional.scaled_dot_product_attention`（两台机器的 `pfl-9g-train-2node` 容器均已安装该封装）。

### 3.4 模型权重转换与数据预处理

1. **HuggingFace 权重转 BMTrain BF16 `.pt`**：
   ```bash
   cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
   python hgface_2_bmtrain.py \
     --input_path /data1/pfl/work/ckpt/9G7B_MHA \
     --output_path /data1/pfl/work/9g_models/7b.pt \
     --dtype bf16
   ```
2. **原始 JSONL 转索引数据集**（以 `alpaca_zh.jsonl` 生成 `data_ralpaca_zh` 为例）：
   ```bash
   cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
   python convert_json2index.py \
     --path /path/to/alpaca_zh.jsonl \
     --language zh \
     --output /data1/pfl/work/CPM-9G-8B/FM_9G/data_test/indexed_data/data_ralpaca_zh
   ```

---

## 4. 单机训练部署与启动（8 卡 / 16 卡）

### 4.1 创建单机容器（宿主机执行）

```bash
IMAGE=61c7edd30785 bash /data1/pfl/prepare_corex_container.sh pfl-9g-train
```

按第 3 节在 `pfl-9g-train` 容器内安装依赖并确认 `ixsmi` 可见全部 16 张 BI-V150。

### 4.2 准备单机软链

```bash
cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
ln -sfn /data1/pfl/work/ckpt/9G7B_MHA ./ckpt
ln -sfn /data1/pfl/work/9g_models ./9g_models
```

### 4.3 启动单机训练

- **单机 8 卡**（使用 `model_configs/7b.json` + `train_configs/7b.json`）：
  ```bash
  docker exec -it pfl-9g-train bash -lc '
    cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
    bash run_bmtrain.sh \
      --config 7b \
      --model_unique 7b_8gpu \
      --n_gpus 8 \
      --train_iters 100 \
      --save_iters 100 \
      --warmup_iters 15 \
      --lr 1e-4
  '
  ```
- **单机 16 卡**（使用 `model_configs/7b_16gpu.json` + `train_configs/7b_16gpu.json`）：
  ```bash
  docker exec -it pfl-9g-train bash -lc '
    cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
    bash run_bmtrain.sh \
      --config 7b_16gpu \
      --model_unique 7b_16gpu \
      --n_gpus 16 \
      --train_iters 100 \
      --save_iters 100 \
      --warmup_iters 15 \
      --lr 1e-4
  '
  ```

### 4.4 Checkpoint 转回 HuggingFace 格式

```bash
docker exec -it pfl-9g-train bash -lc '
  cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
  python bmtrain_2_hgface.py \
    --input_path ./data/checkpoints/7b_8gpu/100/fm9g_live_checkpoint-100.pt \
    --output_path /data1/pfl/work/9g_models/hf-100 \
    --model_config model_configs/7b.json \
    --tokenizer_path ./ckpt
'
```

---

## 5. 双机 32 卡训练部署与启动（`10.31.10.137` + `10.31.10.145`）

### 5.1 前置检查

1. **免密 SSH**：确保 `10.31.10.137` 可免密 `ssh root@10.31.10.145`。
2. **InfiniBand 链路**：两机 `mlx5_0` 端口状态为 `ACTIVE / LinkUp`（100 Gb/s）。
3. **显卡空闲**：两机执行 `ixsmi` 确认全部 32 张卡无残留占用。

### 5.2 创建双机专用 Host 网络容器

双机必须使用 `--network host --ipc host --pid host --ulimit memlock=-1`，脚本会自动识别 `docker`（`n137`）与 `nerdctl -n default`（`n145`）：

- **在 Node 0（`10.31.10.137`）**：
  ```bash
  # 可直接复用已装好环境的单机容器 commit 为双机镜像，避免重复安装
  docker commit pfl-9g-train pfl-9g-train-2node:corex5.0.1
  bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/prepare_container_2node.sh pfl-9g-train-2node
  ```
- **在 Node 1（`10.31.10.145`）**：
  ```bash
  # 先从 Node 0 同步脚本与数据
  bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/sync_to_145.sh

  # 在 10.31.10.145 上基于本地 corex:5.0.1 镜像创建容器
  ssh root@10.31.10.145 'bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/prepare_container_2node.sh pfl-9g-train-2node'
  ```
  并在 `10.31.10.145` 的 `pfl-9g-train-2node` 容器内完成第 3 节依赖安装（或从 `n137` 打包拷贝已编译的 `bmtrain*`、`cpm_kernels*`、`flash_attn*` 到 `/usr/local/lib/python3.12/dist-packages`）。

### 5.3 准备运行时数据目录与同步

在 `10.31.10.137` 上准备双机运行时目录（仅同步轻量分词器与索引数据，**15 GB 权重 `7b.pt` 只需在 Node 0 存在**，`bmt.load` 仅由 Rank 0 读取并经 IB 广播至全部 32 卡）：

```bash
mkdir -p /data1/pfl/work_2node/{ckpt,data,models,output/checkpoints,output/logs,output/tensorboard}
rsync -a --exclude='pytorch_model.bin' /data1/pfl/work/ckpt/9G7B_MHA/ /data1/pfl/work_2node/ckpt/
rsync -a /data1/pfl/work/CPM-9G-8B/FM_9G/data_test/indexed_data/data_ralpaca_zh/ /data1/pfl/work_2node/data/data_ralpaca_zh/
ln -sfn /data1/pfl/work/9g_models/7b.pt /data1/pfl/work_2node/models/7b.pt

# 一键同步 FM_9G 代码、multi_node 配置/脚本以及 ckpt/data 到 10.31.10.145
bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/sync_to_145.sh
```

### 5.4 检查集群拓扑配置（`multi_node/env_2node.sh`）

关键默认环境变量（按需在 `env_2node.sh` 中修改或启动前覆盖）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `NNODES` / `GPUS_PER_NODE` | `2` / `16` | 总卡数 `world_size = 32` |
| `MASTER_ADDR` / `MASTER_PORT` | `10.31.10.137` / `29800` | 使用静态 IP 与空闲端口 |
| `NODE0_IFACE` / `NODE1_IFACE` | `ens1f0` / `bond0` | 各节点管理网卡名（供 `NCCL/GLOO_SOCKET_IFNAME`） |
| `COMM_MODE` / `IB_HCA` | `ib` / `mlx5_0` | 默认启用 100Gb IB；传 `--comm_mode tcp` 可回退至 10GbE |
| `FM9G_LOCAL_FS` | `1` | 非共享本地 `/data1` 落盘开关，避免 Rank 0 等待远端 `.save_done` 死锁 |

### 5.5 32 卡跨机 IB 连通性与带宽冒烟测试

```bash
# Node 1（后台拉起）
ssh root@10.31.10.145 "
  nohup nerdctl -n default exec pfl-9g-train-2node bash -lc '
    export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:\$LD_LIBRARY_PATH
    export NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0
    export NCCL_IB_DISABLE=0 NCCL_IB_HCA=mlx5_0
    torchrun --nnodes=2 --nproc_per_node=16 --node_rank=1 \
      --master_addr=10.31.10.137 --master_port=29610 \
      /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/test_nccl_2node.py
  ' > /data1/pfl/work_2node/output/logs/smoke_node1_145.log 2>&1 < /dev/null &
"

# Node 0（前台观察结果）
docker exec pfl-9g-train-2node bash -lc '
  export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:$LD_LIBRARY_PATH
  export NCCL_SOCKET_IFNAME=ens1f0 GLOO_SOCKET_IFNAME=ens1f0
  export NCCL_IB_DISABLE=0 NCCL_IB_HCA=mlx5_0
  torchrun --nnodes=2 --nproc_per_node=16 --node_rank=0 \
    --master_addr=10.31.10.137 --master_port=29610 \
    /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/test_nccl_2node.py
'
```

实测参考输出：`[BENCH 32-GPU 64MB BF16 AllReduce] avg=17.73 ms | algbw=3.79 GB/s | busbw=7.33 GB/s`。

### 5.6 一键启动与停止双机训练（在 `10.31.10.137` 宿主机执行）

- **默认配置启动（100 iters，第 100 步保存 checkpoint）**：
  ```bash
  bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/launch_2node.sh
  ```
- **通过命令行覆盖常用参数**：
  ```bash
  bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/launch_2node.sh \
    --model_unique 7b_2node_32gpu \
    --train_iters 100 \
    --save_iters 100 \
    --warmup_iters 15 \
    --lr 1e-4
  ```
- **如需切回 10GbE TCP 验证对比**：追加 `--comm_mode tcp`。
- **一键停止双机训练并检查两机 GPU 释放情况**：
  ```bash
  bash /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node/stop_2node.sh
  ```
- **训练日志与权重位置**：
  - Node 0 日志：`/data1/pfl/work_2node/output/logs/node0_137_<timestamp>.log`
  - Node 1 日志（位于 `10.31.10.145`）：`/data1/pfl/work_2node/output/logs/node1_145_<timestamp>.log`
  - 完整模型权重（位于 Node 0）：`/data1/pfl/work_2node/output/checkpoints/<model_unique>/<step>/fm9g_2node_checkpoint-<step>.pt`

---

## 6. 实测性能参考（`max_length=4096, batch_size=1, BF16, ZeRO-3 + offload`）

| 规模 | 节点配置 | 稳态单步耗时 | 单步有效 Tokens | 有效吞吐 | 单卡显存（alloc / reserved） | 100 步 Loss 变化 |
|---|---|---:|---:|---:|---:|---|
| 单机 8 卡 | 1 × 8 BI-V150 | `6.04 s/iter` | ~`31.9K` | ~`5,280 tok/s` | `7.15 / 9.30 GB` | `3.4108 -> 1.3659` |
| 单机 16 卡 | 1 × 16 BI-V150 | `6.78 s/iter` | ~`63.8K` | ~`9,420 tok/s` | `5.36 / 7.73 GB` | `3.4349 -> 1.4103`（15 步截停） |
| 双机 32 卡（IB） | 2 × 16 BI-V150 | `7.95 s/iter` | ~`127.6K` | ~`16,053 tok/s` | `4.47 / 6.97 GB` | `3.3390 -> 0.7048`（最低 `0.6783`） |

---

## 7. 常见问题与避坑速查

1. **保存 Checkpoint 时宿主机 CPU 内存 OOM**：
   - `FM_9G/fm9g/utils/exporter.py` 已修复：同步保存（`async_save=False`）时跳过约 91 GB 的 `deepcopy(optimizer.state_dict())`，并先释放 `model_state` 再写 `.opt`。
2. **双机非共享 `/data1` 保存 Checkpoint 死锁**：
   - 双机脚本已默认导出 `FM9G_LOCAL_FS=1`，Rank 0 等待本机 `local_size=16` 个 `.save_done` 并在保存末尾 `bmt.synchronize()`。
3. **Node 1 报错 `FileNotFoundError` 找不到 `models/` 目录**：
   - `exporter.load_log_ckpt` 会在所有 rank 调用 `os.listdir(dirname(args.load))`；即使不拷贝 `7b.pt` 到 Node 1，也必须保留空的 `/data1/pfl/work_2node/models/` 目录（`sync_to_145.sh` 会自动创建）。
4. **`torchrun` 跨机解析主机名失败**：
   - `scripts/run_node_common.sh` 使用静态 `--master_addr=10.31.10.137 --master_port=29800`，避免 c10d 将主节点解析为未配置 DNS 的主机名 `n137`。
5. **端口冲突（`EADDRINUSE`）**：
   - 默认端口已避开常用 `29600` 改为 `29800`，如需临时更换可直接追加 `--master_port <port>`。
6. **`nerdctl` 创建容器报 `-i and -d cannot be specified together`**：
   - `prepare_container_2node.sh` 已统一改为 `run -d ... sleep infinity`，同时兼容 `docker` 与 `nerdctl`。

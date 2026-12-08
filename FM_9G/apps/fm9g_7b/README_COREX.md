# FM9G-7B CoreX 5.0.1（BI-V150）单机与多机通用部署文档

本文档说明在 **天数智芯 BI-V150 + CoreX 5.0.1** 环境下部署与运行 **九格 7B（FM9G-7B / Dragonfly）** 单机及 **任意多机（2 / 4 / 8 / 16 机）** BMTrain 训练的最简流程。

多机脚本位于 `FM_9G/apps/fm9g_7b/multi_node/`，已全面解耦硬件与环境假设：
- **换机器 IP**：仅需修改 `hosts.txt`（零代码改动）。
- **任意节点数（如 8 机 128 卡）**：在 `hosts.txt` 中写入 N 行 IP 即可，所有节点自动并行初始化、并行同步、并行启停。
- **共享 / 非共享存储自动适配**：默认 `SHARED_FS=auto` 自动探测（也可显式指定 `--shared_fs 1|0`），同时支持全共享（NFS/Lustre）、全本地 NVMe、以及“共享数据 + 本地代码”混合架构。
- **自动硬件探测**：每个节点自动识别 `docker` / `nerdctl`、自动识别管理网卡 `IFACE`（纯 Python 标准库，无需容器内安装 `iproute2`）、自动识别卡数 `GPUS_PER_NODE` 与活跃 InfiniBand HCA（无 IB 时自动回退至 TCP）。

---

## 1. 最简三步上手（多机通用）

假设已在 **Node 0（主节点）** 准备好代码、基础权重 `7b.pt`、分词器与索引数据，且 Node 0 到其他节点已打通免密 SSH（`ssh-copy-id root@<worker_ip>`）：

```bash
cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b/multi_node

# 第 1 步：填写集群节点列表（第 1 行自动作为 Node 0 / MASTER_ADDR，写几行就是几机）
cat > hosts.txt <<'EOF'
10.31.10.137
10.31.10.145
EOF

# 第 2 步：一键完成全部节点环境准备（创建容器 + 安装依赖/BMTrain/flash_attn + 同步数据 + 跑通 IB/NCCL 冒烟测试）
bash setup_cluster.sh

# 第 3 步：一键启动多机训练（前台流式输出 Node 0 日志，自动拉起所有 Worker）
bash launch_cluster.sh
```

一键停止全部节点训练并检查 GPU 释放：
```bash
bash stop_cluster.sh
```

> 幂等性保证：重复执行 `setup_cluster.sh` 时，已就绪的容器与 Python 依赖会自动秒级跳过（`[ENV READY]`）；修改代码后只需跑 `bash sync_cluster.sh` 即可并行同步全部节点（若为共享存储会自动跳过）。

---

## 2. 场景指南：换机器 IP / 8 机扩展 / 共享与非共享存储

### 2.1 换机器 IP 如何部署（零代码改动）

当迁移到全新的一组机器（IP 变更、网卡名不同、甚至部分节点用 `docker` 部分用 `nerdctl`）时：

1. 将 Node 0 到各新 Worker 的免密 SSH 配好（`ssh-keygen && ssh-copy-id root@<ip>`）。
2. 修改 `multi_node/hosts.txt`，填入新的节点 IP（每行 1 个，第 1 行即主节点 `MASTER_ADDR`）：
   ```text
   # 格式：<IP或主机名> [可选: 显式指定管理网卡名，留空自动探测]
   192.168.10.11
   192.168.10.12
   ```
   - 仅在单机多业务网卡且希望强绑某个网口时，才需写第 2 列（如 `192.168.10.11 bond0`）；默认留空会自动匹配该 IP 对应的网卡。
3. 执行 `bash setup_cluster.sh` → `bash launch_cluster.sh` 即可。
   - 若新机器 SSH 端口非 22 或非 root 用户，可在执行前导出：`export SSH_USER=ubuntu SSH_PORT=2222`。
   - 若新机器有多个活跃 IB 网口（如 `mlx5_0,mlx5_1`），默认 `IB_HCA=auto` 会自动全部启用；如需限定网口或走以太网，可设置 `IB_HCA=mlx5_0` 或传 `--comm_mode tcp`。

### 2.2 扩展到 8 机（或其他任意节点数：4 机 / 16 机）

1. **直接写 8 行 IP 到 hostfile**（可另存为 `hosts_8node.txt` 与 2 机配置共存）：
   ```text
   10.31.10.101
   10.31.10.102
   10.31.10.103
   10.31.10.104
   10.31.10.105
   10.31.10.106
   10.31.10.107
   10.31.10.108
   ```
2. **一键初始化与启动 8 机（8 × 16 = 128 卡）**：
   ```bash
   # 并行完成 8 台机器的容器创建、环境安装、代码/数据同步与 128 卡 IB 冒烟测试
   bash setup_cluster.sh --hostfile hosts_8node.txt

   # 启动 8 机训练（命令行参数直接覆盖默认 JSON 配置）
   bash launch_cluster.sh \
     --hostfile hosts_8node.txt \
     --model_unique 7b_8node_128gpu \
     --train_iters 500 \
     --save_iters 100 \
     --warmup_iters 30 \
     --lr 2e-4
   ```
3. **多机扩展参数建议（`max_length=4096, batch_size=1`）**：

| 规模 | 总卡数 | 单步有效 Tokens | 建议 `lr`（参考） | 建议 `warmup_iters` | 数据集注意点 |
|---|---:|---:|---:|---:|---|
| 1 机 16 卡 | 16 | ~`64K` | `1e-4` | `15` | 适合调试与小规模 SFT |
| 2 机 32 卡 | 32 | ~`128K` | `1e-4` ~ `1.5e-4` | `15` ~ `20` | 已完整实测验证 |
| 4 机 64 卡 | 64 | ~`256K` | `1.5e-4` ~ `2e-4` | `20` ~ `30` | 确认训练语料 token 总量足够 |
| 8 机 128 卡 | 128 | ~`512K` | `2e-4` ~ `3e-4` | `30` ~ `50` | 每 100 步消耗 ~`51M` tokens，建议换用大规模语料 |

> 扩展提示：如果仅在 Node 0 放了 15 GB 预训练权重 `7b.pt`，扩展到 8 机时 **无需** 将 `7b.pt` 拷贝到其他 7 台机器！`bmt.load` 仅由 Rank 0 读取并经 InfiniBand 广播至全部 128 卡；`sync_cluster.sh` 会自动在各 Worker 创建空的 `models/` 目录以避免 `os.listdir` 报错。

### 2.3 共享存储（NFS / Lustre / GPFS）vs 非共享本地 NVMe 存储

默认 `SHARED_FS=auto` 会在执行 `setup_cluster.sh` / `sync_cluster.sh` / `launch_cluster.sh` 时自动通过探针文件检测 `RUNTIME_DIR` 和 `FM9G_ROOT` 是否跨机共享，也可显式用 `--shared_fs 1` 或 `--shared_fs 0` 指定。

#### 方案 A：共享存储（如 `/mnt/nfs/fm9g` 或 `/lustre/fm9g` 挂载到所有节点）

```bash
# 指定共享存储路径（若该目录不在 /data1 下，需把挂载根目录加入 EXTRA_MOUNTS 让容器可见）
export RUNTIME_DIR=/mnt/nfs/fm9g
export EXTRA_MOUNTS="/mnt/nfs:/mnt/nfs"
# SHARED_FS 默认 auto 即可自动识别为 1，也可显式导出 SHARED_FS=1

bash setup_cluster.sh --hostfile hosts_8node.txt
bash launch_cluster.sh --hostfile hosts_8node.txt
```

- 自动行为：
  - `RESOLVED_SHARED_FS=1`，自动设置 **`FM9G_LOCAL_FS=0`**（`exporter.py` 中 Rank 0 等待全部 `world_size` 个 `.save_done` 标记后写入完整共享 checkpoint，所有节点的优化器分片 `.opt` 与 dataloader 状态统一落在共享目录）。
  - 若代码库 `FM9G_ROOT` 也在共享盘上，`sync_cluster.sh` **完全跳过 `rsync`**；若数据在 NFS 而代码在本地盘（混合架构），会自动仅同步代码、跳过数据同步。
  - 断点续训（`--resume_ckpt <step>`）在共享存储上直接开箱可用。

#### 方案 B：非共享本地存储（各机独立 NVMe，如默认 `/data1/pfl/work_2node`）

```bash
# 使用默认 /data1/pfl/work_2node（各机本地 NVMe），SHARED_FS=auto 自动识别为 0
bash setup_cluster.sh --hostfile hosts.txt
bash launch_cluster.sh --hostfile hosts.txt
```

- 自动行为：
  - `RESOLVED_SHARED_FS=0`，自动设置 **`FM9G_LOCAL_FS=1`**（`exporter.py` 中 Rank 0 仅等待本机 `local_size` 个 `.save_done` 并在同步保存末尾执行 `bmt.synchronize()`，彻底避免非共享盘死锁）。
  - `setup_cluster.sh` / `sync_cluster.sh` 自动将代码、分词器（~5 MB）、索引数据集以及预编译好的 `bmtrain_corex.tar.gz` **并行 `rsync`** 到全部 Worker（跳过 15 GB `7b.pt`）。
  - 保存的完整模型权重位于 **Node 0** 的 `${RUNTIME_DIR}/output/checkpoints/<model_unique>/<step>/fm9g_multi_checkpoint-<step>.pt`（可直接用于推理或转 HF）；各机本地保存对应节点 rank 的优化器分片（`.opt`）。只要保持各节点 `node_rank` 与本地目录不变，仍可直接 `--resume_ckpt <step>` 续训。

---

## 3. 目录结构与单/多机隔离设计

单机与多机共用同一份 `CPM-9G-8B` 源码，但 **容器、配置、启动脚本与训练输出完全隔离**：

```text
/data1/pfl/
├── prepare_corex_container.sh                         # 单机容器脚本（bridge 网络，容器名 pfl-9g-train）
├── work/
│   ├── BMTrain/                                       # CoreX 5.0.1 适配版 BMTrain 源码
│   ├── ckpt/9G7B_MHA/                                 # HF 原始 9G-7B 权重与分词器
│   ├── 9g_models/7b.pt                                # 转换后的 BMTrain BF16 权重（15 GB）
│   └── CPM-9G-8B/FM_9G/
│       ├── fm9g/utils/exporter.py                     # CPU OOM 修复 + FM9G_LOCAL_FS=0/1 双模式
│       └── apps/fm9g_7b/
│           ├── finetune_dragonfly.py                  # 训练主入口
│           ├── run_bmtrain.sh                         # 单机启动脚本
│           ├── {model,train,dataset}_configs/         # 单机配置（与多机隔离）
│           └── multi_node/                            # N 机通用集群套件（与单机完全隔离）
│               ├── hosts.txt                          # 唯一需要修改的节点列表（IP + 可选 NIC）
│               ├── env_cluster.sh                     # 集群配置默认值与辅助函数（含 SHARED_FS 探测）
│               ├── setup_cluster.sh                   # 一键 N 机初始化（容器+依赖+同步+冒烟测试）
│               ├── launch_cluster.sh                  # 一键 N 机启动训练
│               ├── stop_cluster.sh                    # 一键 N 机停止训练
│               ├── sync_cluster.sh                    # 并行同步脚本（共享存储自动跳过）
│               ├── test_cluster.sh                    # 一键 N 机 IB/NCCL + BMTrain 冒烟与带宽测试
│               ├── test_nccl_cluster.py               # 冒烟测试 Python 脚本
│               ├── prepare_container.sh               # 单节点 host 网络容器创建（自动适配 docker/nerdctl）
│               ├── install_env_in_container.sh        # 容器内幂等依赖安装（含预编译 bmtrain 缓存复用）
│               ├── flash_attn_shim/                   # PyTorch 2.13 varlen_attn 兼容层（随仓库分发）
│               ├── configs/                           # 多机独立配置（dataset_multi.json 支持路径占位符）
│               │   ├── model_7b_multi.json
│               │   ├── train_7b_multi.json
│               │   ├── dataset_multi.json
│               │   └── script_cpmc_multi.py
│               └── scripts/
│                   ├── detect_net.py                  # 纯 Python stdlib 自动探测 NIC 与活跃 IB HCA
│                   └── run_node.sh                    # 通用 Worker 启动脚本（适用于任意 node_rank）
└── work_2node/                                        # 默认 RUNTIME_DIR（可改为 NFS 共享路径）
    ├── ckpt/                                          # 仅分词器文件（~5 MB）
    ├── data/data_ralpaca_zh/                          # 索引数据集
    ├── models/                                        # Node 0 放 7b.pt（或软链）；其他节点保持空目录
    ├── .pkg_cache/bmtrain_corex.tar.gz                # 自动缓存的已编译 BMTrain（新节点秒装免重编）
    └── output/{checkpoints,logs,tensorboard}/         # 训练产出、日志与 TensorBoard
```

---

## 4. 首次在 Node 0 准备模型权重与数据

若从全新环境开始（还没有 `7b.pt` 和索引数据集），仅需在 **Node 0** 执行一次：

1. **HuggingFace 权重转 BMTrain BF16 `.pt`**（在容器内执行）：
   ```bash
   cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
   python hgface_2_bmtrain.py \
     --input_path /data1/pfl/work/ckpt/9G7B_MHA \
     --output_path /data1/pfl/work/9g_models/7b.pt \
     --dtype bf16
   ```
2. **原始 JSONL 转索引数据集**（以 `alpaca_zh.jsonl` 为例）：
   ```bash
   cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
   python convert_json2index.py \
     --path /path/to/alpaca_zh.jsonl \
     --language zh \
     --output /data1/pfl/work/CPM-9G-8B/FM_9G/data_test/indexed_data/data_ralpaca_zh
   ```
3. **填充 `RUNTIME_DIR`**（无论本地 `/data1/pfl/work_2node` 还是共享 `/mnt/nfs/fm9g`）：
   ```bash
   export RUNTIME_DIR="${RUNTIME_DIR:-/data1/pfl/work_2node}"
   mkdir -p "${RUNTIME_DIR}"/{ckpt,data,models,output/checkpoints,output/logs,output/tensorboard}
   rsync -a --exclude='pytorch_model.bin' --exclude='*.safetensors' \
     /data1/pfl/work/ckpt/9G7B_MHA/ "${RUNTIME_DIR}/ckpt/"
   rsync -a /data1/pfl/work/CPM-9G-8B/FM_9G/data_test/indexed_data/data_ralpaca_zh/ \
     "${RUNTIME_DIR}/data/data_ralpaca_zh/"
   ln -sfn /data1/pfl/work/9g_models/7b.pt "${RUNTIME_DIR}/models/7b.pt"
   ```

> 注：新机器的容器内环境（Python 依赖、NumPy 1.26.4、CoreX 适配版 `BMTrain`、`flash_attn` varlen shim）均已由 `setup_cluster.sh` 自动调用 `install_env_in_container.sh` 完成；Node 0 会自动打包 `.pkg_cache/bmtrain_corex.tar.gz`，其余 Worker 直接解压秒装，无需重复编译 C++/CUDA。
>
> 如需手动从源码编译 CoreX 5.0.1 版 `BMTrain`（位于 `/data1/pfl/work/BMTrain`，已适配 `ivcore11`、CoreX BF16、`has_inf_nan.cu`）：
> ```bash
> cd /data1/pfl/work/BMTrain
> CUDA_HOME=/usr/local/corex NCCL_INCLUDE_DIR=/usr/local/corex/include NCCL_LIB_DIR=/usr/local/corex/lib64 \
>   pip install --no-deps --no-build-isolation .
> ```

---

## 5. 单机训练快速参考（8 卡 / 16 卡）

- **准备单机容器与软链**：
  ```bash
  IMAGE=61c7edd30785 bash /data1/pfl/prepare_corex_container.sh pfl-9g-train
  cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
  ln -sfn /data1/pfl/work/ckpt/9G7B_MHA ./ckpt
  ln -sfn /data1/pfl/work/9g_models ./9g_models
  ```
- **单机 8 卡 / 16 卡启动**：
  ```bash
  # 8 卡（--config 7b --n_gpus 8）或 16 卡（--config 7b_16gpu --n_gpus 16）
  docker exec -it pfl-9g-train bash -lc '
    cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
    bash run_bmtrain.sh --config 7b_16gpu --model_unique 7b_16gpu --n_gpus 16 \
      --train_iters 100 --save_iters 100 --warmup_iters 15 --lr 1e-4
  '
  ```
- **Checkpoint 转回 HuggingFace 格式**：
  ```bash
  docker exec -it pfl-9g-train-2node bash -lc '
    cd /data1/pfl/work/CPM-9G-8B/FM_9G/apps/fm9g_7b
    python bmtrain_2_hgface.py \
      --input_path /data1/pfl/work_2node/output/checkpoints/<model_unique>/100/fm9g_multi_checkpoint-100.pt \
      --output_path /data1/pfl/work/9g_models/hf-100 \
      --model_config multi_node/configs/model_7b_multi.json \
      --tokenizer_path /data1/pfl/work_2node/ckpt
  '
  ```

---

## 6. 实测硬件与性能汇总（`max_length=4096, batch_size=1, BF16, ZeRO-3 + offload`）

测试平台：Iluvatar BI-V150（32 GB × 16 卡/节点）+ CoreX 5.0.1 + ConnectX-6 100Gb InfiniBand（`mlx5_0`）+ PyTorch `2.13.0+corex.5.0.1`。

| 规模 | 节点配置 | 稳态单步耗时 | 单步有效 Tokens | 有效吞吐 | 单卡显存（alloc / reserved） | 100 步 Loss 变化 |
|---|---|---:|---:|---:|---:|---|
| 单机 8 卡 | 1 × 8 BI-V150 | `6.04 s/iter` | ~`31.9K` | ~`5,280 tok/s` | `7.15 / 9.30 GB` | `3.4108 -> 1.3659` |
| 单机 16 卡 | 1 × 16 BI-V150 | `6.78 s/iter` | ~`63.8K` | ~`9,420 tok/s` | `5.36 / 7.73 GB` | `3.4349 -> 1.4103`（15 步截停） |
| 双机 32 卡（IB） | 2 × 16 BI-V150 | `7.95 s/iter` | ~`127.6K` | ~`16,053 tok/s` | `4.47 / 6.97 GB` | `3.3390 -> 0.7048`（最低 `0.6783`） |

> 32 卡跨机 64MB BF16 AllReduce 实测带宽：`avg=17.46 ms | algbw=3.84 GB/s | busbw=7.45 GB/s`（经 `bash test_cluster.sh` 一键验证）。

---

## 7. 常用环境变量与排错速查

### 常用覆盖变量（均可在 `env_cluster.sh` 或命令前直接导出）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOSTFILE` | `multi_node/hosts.txt` | 集群节点列表（也可用 `--hostfile` 指定） |
| `RUNTIME_DIR` | `/data1/pfl/work_2node` | 运行时数据/模型/日志/Checkpoint 根目录（共享盘直接改这里） |
| `SHARED_FS` | `auto` | `auto` 自动探测 / `1` 强制共享盘 / `0` 强制本地盘 |
| `EXTRA_MOUNTS` | 空 | 额外挂载进容器的目录，逗号分隔，如 `/mnt/nfs:/mnt/nfs,/data2:/data2` |
| `CONTAINER_NAME` | `pfl-9g-train-2node` | 多机容器名（所有节点统一） |
| `GPUS_PER_NODE` | `auto` | 默认经 `ixsmi` 自动探测；也可手动指定如 `8` |
| `COMM_MODE` / `IB_HCA` | `ib` / `auto` | 默认自动探测所有 `ACTIVE` IB HCA；无 IB 自动回退 TCP，或传 `--comm_mode tcp` |
| `MASTER_PORT` | `29800` | 若端口冲突可传 `--master_port 29900` |
| `SSH_USER` / `SSH_PORT` | `root` / `22` | 跨机 SSH 用户名与端口 |

### 常见避坑

1. **保存 Checkpoint 时宿主机 CPU 内存 OOM**：`FM_9G/fm9g/utils/exporter.py` 已修复（同步保存跳过 ~91 GB `deepcopy(optimizer.state_dict())` 并先释放 `model_state` 再写 `.opt`）。
2. **非共享盘保存 Checkpoint 死锁**：`SHARED_FS=0` 时自动启用 `FM9G_LOCAL_FS=1`，Rank 0 等待本机 `local_size` 个 `.save_done` 并在末尾执行 `bmt.synchronize()`。
3. **精简容器缺少 `ip` / `ifconfig` 命令**：`scripts/detect_net.py` 采用纯 Python 3 标准库（`SIOCGIFCONF` + `/proc/net/route` + `/sys/class/infiniband`）探测网卡与 IB HCA，无任何系统包依赖。
4. **`docker` 与 `nerdctl` 混用集群**：`prepare_container.sh`、`setup_cluster.sh`、`launch_cluster.sh`、`stop_cluster.sh` 均按节点自动检测并选择 `docker` 或 `nerdctl -n default`，支持同一集群内混用。
5. **新机器离线 / 无外网 pip 源**：提前在有网机器 `docker commit` / `docker save` 已装好环境的容器镜像并 `docker load`（或 `nerdctl load`）到各新节点，`prepare_container.sh` 会自动识别镜像，且 `install_env_in_container.sh` 检测到 `[ENV READY]` 后直接跳过 `pip install`。

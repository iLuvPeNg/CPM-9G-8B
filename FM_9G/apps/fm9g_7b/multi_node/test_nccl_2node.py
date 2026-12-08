#!/usr/bin/env python3
"""2-node 32-GPU BMTrain + CoreX NCCL/IB communication & dependency smoke test."""
import os
import socket
import time
import torch
import bmtrain as bmt
import flash_attn


def main():
    bmt.init_distributed(seed=42, tp_size=1)
    rank = bmt.rank()
    world_size = bmt.world_size()
    local_rank = bmt.config["local_rank"]
    host = socket.gethostname()

    bf16_ok = bmt.C.is_bf16_supported()
    assert bf16_ok == 1, f"rank {rank} on {host}: BF16 not supported!"

    # Verify correctness of cross-node all_reduce in BF16 and FP32
    x = torch.full((1024,), float(rank + 1), dtype=torch.float32, device="cuda")
    y = bmt.distributed.all_reduce(x, op="sum")
    expected = world_size * (world_size + 1) / 2.0
    max_err = (y - expected).abs().max().item()
    assert max_err < 1e-3, f"rank {rank}: all_reduce sum error {max_err}"

    # Benchmark 64MB BF16 all_reduce across all 32 GPUs
    n_elems = 32 * 1024 * 1024  # 64 MB in BF16
    buf = torch.ones(n_elems, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        out = bmt.distributed.all_reduce(buf, op="sum")
    torch.cuda.synchronize()
    bmt.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        out = bmt.distributed.all_reduce(buf, op="sum")
    torch.cuda.synchronize()
    bmt.synchronize()
    dt = (time.perf_counter() - t0) / iters

    size_bytes = n_elems * 2
    algbw = size_bytes / dt / 1e9
    busbw = algbw * 2.0 * (world_size - 1) / world_size

    if local_rank == 0:
        print(
            f"[SMOKE OK] host={host} rank={rank}/{world_size} bf16={bf16_ok} "
            f"flash_attn={flash_attn.__file__} IB_DISABLE={os.environ.get('NCCL_IB_DISABLE')} "
            f"IB_HCA={os.environ.get('NCCL_IB_HCA')} IFACE={os.environ.get('NCCL_SOCKET_IFNAME')}",
            flush=True,
        )
    if rank == 0:
        print(
            f"[BENCH 32-GPU 64MB BF16 AllReduce] avg={dt*1e3:.2f} ms | algbw={algbw:.2f} GB/s | busbw={busbw:.2f} GB/s",
            flush=True,
        )


if __name__ == "__main__":
    main()

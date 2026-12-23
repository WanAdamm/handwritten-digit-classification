"""MPI Data-Parallel Training Script for MNIST Digit Classification.

CST435 Parallel Processing - MPI (mpi4py) Distributed Benchmark

Features:
- Data-parallel neural network training using mpi4py (OpenMPI) collectives.
- Enforces single-thread CPU execution per MPI rank (torch.set_num_threads(1)).
- Synchronizes initial weights from Rank 0 via MPI.Bcast.
- Partitions dataset across ranks with PyTorch DistributedSampler.
- Averages gradients across all ranks every step via a single fused MPI.Allreduce.
- Aggregates epoch metrics via MPI.Allreduce and synchronizes timing via MPI.Barrier.
- Supports Strong Scaling (default) and Weak Scaling modes.
"""

from __future__ import annotations

import argparse
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Tuple

# Enforce single-thread BLAS/OpenMP before importing NumPy/PyTorch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from mpi4py import MPI
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler, Subset

# Ensure src directory is in sys.path when invoked from repository root or external directories
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import get_mnist_datasets
from model import count_parameters, get_model


def set_seed(seed: int = 42) -> None:
    """Set seeds across Python, NumPy, and PyTorch for reproducible execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def evaluate(model: nn.Module, data_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
    """Evaluate model loss and accuracy on evaluation dataset (executed on Rank 0)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = (correct / total) * 100.0
    return avg_loss, accuracy


def broadcast_parameters(model: nn.Module, comm: MPI.Comm, root: int = 0) -> None:
    """Broadcast all model parameters from root rank so every worker starts identically."""
    params = [p for p in model.parameters() if p.requires_grad]
    total_numel = sum(p.numel() for p in params)
    flat_buf = np.empty(total_numel, dtype=np.float32)

    if comm.Get_rank() == root:
        offset = 0
        for p in params:
            n = p.numel()
            flat_buf[offset : offset + n] = p.detach().cpu().numpy().ravel()
            offset += n

    comm.Bcast(flat_buf, root=root)

    if comm.Get_rank() != root:
        offset = 0
        with torch.no_grad():
            for p in params:
                n = p.numel()
                chunk = flat_buf[offset : offset + n].reshape(p.shape)
                p.copy_(torch.from_numpy(chunk))
                offset += n


def allreduce_gradients(
    model: nn.Module,
    comm: MPI.Comm,
    world_size: int,
    send_buf: np.ndarray,
    recv_buf: np.ndarray,
) -> None:
    """Flatten gradients, average across all MPI ranks via MPI.Allreduce, and write back."""
    params = [p for p in model.parameters() if p.requires_grad]

    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            send_buf[offset : offset + n] = p.grad.detach().cpu().numpy().ravel()
        else:
            send_buf[offset : offset + n] = 0.0
        offset += n

    comm.Allreduce(send_buf, recv_buf, op=MPI.SUM)
    recv_buf /= float(world_size)

    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            chunk = recv_buf[offset : offset + n].reshape(p.shape)
            p.grad.copy_(torch.from_numpy(chunk))
        offset += n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MPI (mpi4py) Data-Parallel MNIST Training on CPU"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=["cnn", "mlp"],
        help="Neural network architecture (default: cnn)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size (Global in strong scaling, per-worker in weak scaling) (default: 128)",
    )
    parser.add_argument(
        "--scaling",
        type=str,
        default="strong",
        choices=["strong", "weak"],
        help="Scaling mode: 'strong' (fixed global batch) or 'weak' (fixed per-worker batch)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for Adam optimizer (default: 0.001)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on training samples for small vs. big dataset scaling (e.g., 10000 vs 60000)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to MNIST raw dataset directory (optional)",
    )
    parser.add_argument(
        "--save-model",
        type=str,
        default=None,
        help="File path to save the trained model weights (optional)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    # 1. Enforce strict single-thread execution per MPI worker process
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # 2. Seed deterministic initialization
    set_seed(args.seed)

    if rank == 0:
        print("=" * 70)
        print(" CST435 Parallel Processing - MPI Data-Parallel Training (mpi4py)")
        print("=" * 70)
        print("Parallelism Strategy:   Data Parallelism (SPMD / Gradient Allreduce)")
        print("Backend:                MPI (OpenMPI / mpi4py)")
        print(f"World Size (Ranks p):   {world_size}")
        print(f"Threads per Rank:       {torch.get_num_threads()}")
        print(f"Scaling Mode:           {args.scaling.upper()}")
        print(f"Global Batch Size:      {args.batch_size}")
        print(f"Model Architecture:     {args.model.upper()}")
        print(f"Epochs:                 {args.epochs}")
        print(f"Learning Rate:          {args.lr}")
        print("=" * 70)

    # 3. Load dataset (Rank 0 loads/downloads first to prevent concurrent download races)
    if rank == 0:
        train_dataset, test_dataset = get_mnist_datasets(args.data_dir)
    comm.Barrier()
    if rank != 0:
        train_dataset, test_dataset = get_mnist_datasets(args.data_dir)

    if args.max_samples is not None:
        if args.max_samples < 1:
            raise ValueError("--max-samples must be >= 1.")
        if args.max_samples < len(train_dataset):
            rng = np.random.default_rng(args.seed)
            subset_indices = rng.choice(len(train_dataset), size=args.max_samples, replace=False).tolist()
            train_dataset = Subset(train_dataset, subset_indices)

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=False,
    )

    if args.scaling == "strong":
        local_batch_size = max(1, args.batch_size // world_size)
    else:
        local_batch_size = args.batch_size

    train_loader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = None
    if rank == 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

    # 4. Initialize model and broadcast weights from Rank 0
    model = get_model(args.model)
    broadcast_parameters(model, comm, root=0)
    num_params = count_parameters(model)
    samples_per_rank = len(train_sampler)
    batches_per_rank = len(train_loader)
    grad_payload_mb = (num_params * 4) / (1024.0 * 1024.0)

    if rank == 0:
        print(f"Trainable Parameters:   {num_params:,} ({grad_payload_mb:.2f} MB/Allreduce)")
        print(f"Dataset Sharding:       {len(train_dataset):,} total -> {samples_per_rank:,} samples/rank ({batches_per_rank} batches/rank)")
        print(f"Local Batch Size:       {local_batch_size} samples/batch/rank (Global: {local_batch_size * world_size})")
        print("-" * 70)

    # Pre-allocate reusable contiguous buffers for fused MPI.Allreduce
    grad_send_buf = np.empty(num_params, dtype=np.float32)
    grad_recv_buf = np.empty(num_params, dtype=np.float32)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 5. Global Synchronization Barrier before starting training timer
    comm.Barrier()
    proc_train_start = time.perf_counter()

    epoch_times = []
    local_comm_time = 0.0
    local_compute_time = 0.0
    total_allreduce_calls = 0
    final_val_loss = 0.0
    final_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_sampler.set_epoch(epoch)
        model.train()

        local_loss = 0.0
        local_correct = 0
        local_total = 0

        for images, labels in train_loader:
            t_comp_start = time.perf_counter()
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            local_compute_time += time.perf_counter() - t_comp_start

            t_comm_start = time.perf_counter()
            allreduce_gradients(model, comm, world_size, grad_send_buf, grad_recv_buf)
            local_comm_time += time.perf_counter() - t_comm_start
            total_allreduce_calls += 1

            t_step_start = time.perf_counter()
            optimizer.step()
            local_compute_time += time.perf_counter() - t_step_start

            local_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            local_correct += (preds == labels).sum().item()
            local_total += labels.size(0)

        # Synchronize and aggregate training metrics across all ranks
        local_metrics = np.array(
            [local_loss, float(local_correct), float(local_total)],
            dtype=np.float64,
        )
        global_metrics = np.empty_like(local_metrics)
        comm.Allreduce(local_metrics, global_metrics, op=MPI.SUM)

        global_loss = float(global_metrics[0] / global_metrics[2])
        global_acc = float((global_metrics[1] / global_metrics[2]) * 100.0)

        epoch_duration = time.perf_counter() - epoch_start
        epoch_times.append(epoch_duration)

        if rank == 0:
            val_loss, val_acc = evaluate(model, test_loader, criterion)
            final_val_loss = val_loss
            final_val_acc = val_acc
            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
                f"Train Loss: {global_loss:.4f} | Train Acc: {global_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                f"Epoch Time: {epoch_duration:.2f}s"
            )

    # 6. Post-training Synchronization Barrier
    comm.Barrier()
    proc_train_total = time.perf_counter() - proc_train_start

    # Aggregate average compute & MPI communication times across ranks
    local_timing = np.array([local_compute_time, local_comm_time], dtype=np.float64)
    sum_timing = np.empty_like(local_timing)
    comm.Allreduce(local_timing, sum_timing, op=MPI.SUM)
    avg_compute_time = float(sum_timing[0] / world_size)
    avg_comm_time = float(sum_timing[1] / world_size)
    comm_overhead_pct = (avg_comm_time / proc_train_total * 100.0) if proc_train_total > 0 else 0.0

    hostname = socket.gethostname()
    print(
        f"[Rank {rank}/{world_size} @ {hostname}] Samples: {samples_per_rank:,} | "
        f"Compute: {local_compute_time:.4f}s | MPI Allreduce: {local_comm_time:.4f}s | "
        f"Total: {proc_train_total:.4f}s"
    )

    if rank == 0:
        total_samples = len(train_dataset) * args.epochs
        throughput = total_samples / proc_train_total
        print("=" * 70)
        print(" [MPI DATA-PARALLEL BENCHMARK SUMMARY]")
        print(f" Process Count (p):       {world_size} Ranks (MPI Backend)")
        print(f" Samples per Rank:        {samples_per_rank:,} samples/epoch")
        print(f" Local Batch Size:        {local_batch_size} samples/rank (Global: {local_batch_size * world_size})")
        print(f" Allreduce Calls:         {total_allreduce_calls} ({grad_payload_mb:.2f} MB/call)")
        print(f" Synchronized Total Time: {proc_train_total:.4f} seconds")
        print(f" Average Epoch Time:      {np.mean(epoch_times):.4f} seconds")
        print(f" Avg Compute Time:        {avg_compute_time:.4f} seconds")
        print(f" Avg MPI Comm Time:       {avg_comm_time:.4f} seconds ({comm_overhead_pct:.1f}% overhead)")
        print(f" Training Throughput:     {throughput:.2f} samples/sec")
        print(f" Final Validation Loss:   {final_val_loss:.4f}")
        print(f" Final Validation Acc:    {final_val_acc:.2f}%")
        print("=" * 70)

        if args.save_model:
            torch.save(model.state_dict(), args.save_model)
            print(f"Model saved to {args.save_model}")

    comm.Barrier()


if __name__ == "__main__":
    main()

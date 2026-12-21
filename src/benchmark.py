"""Automated Benchmarking Suite for CST435 Parallel Processing.

Executes sequential baseline and parallel runs across process counts p in {1, 2, 4, 8}.
Measures execution time (T_p), calculates Speedup (S_p) and Parallel Efficiency (E_p),
and outputs formatted Markdown and ASCII tables.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_command(cmd: list[str]) -> tuple[int, str]:
    """Run a shell command and return exit code and combined stdout/stderr."""
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode, result.stdout


def parse_output(output: str) -> dict:
    """Parse timing, throughput, and accuracy metrics from benchmark script output."""
    metrics = {
        "sync_time": None,
        "epoch_time": None,
        "compute_time": None,
        "comm_time": None,
        "comm_overhead_pct": None,
        "samples_per_rank": None,
        "local_batch_size": None,
        "throughput": None,
        "val_acc": None,
        "val_loss": None,
    }

    m_sync = re.search(r"(?:Total Training Time|Synchronized Total Time):\s+([\d\.]+)\s+seconds", output)
    if m_sync:
        metrics["sync_time"] = float(m_sync.group(1))

    m_epoch = re.search(r"Average Epoch Time:\s+([\d\.]+)\s+seconds", output)
    if m_epoch:
        metrics["epoch_time"] = float(m_epoch.group(1))

    m_comp = re.search(r"Avg Compute Time:\s+([\d\.]+)\s+seconds", output)
    if m_comp:
        metrics["compute_time"] = float(m_comp.group(1))

    m_comm = re.search(r"Avg MPI Comm Time:\s+([\d\.]+)\s+seconds\s+\(([\d\.]+)%\s+overhead\)", output)
    if m_comm:
        metrics["comm_time"] = float(m_comm.group(1))
        metrics["comm_overhead_pct"] = float(m_comm.group(2))

    m_spr = re.search(r"Samples per Rank:\s+([\d,]+)", output)
    if m_spr:
        metrics["samples_per_rank"] = int(m_spr.group(1).replace(",", ""))

    m_lbs = re.search(r"Local Batch Size:\s+(\d+)", output)
    if m_lbs:
        metrics["local_batch_size"] = int(m_lbs.group(1))

    m_tp = re.search(r"Training Throughput:\s+([\d\.]+)\s+samples/sec", output)
    if m_tp:
        metrics["throughput"] = float(m_tp.group(1))

    m_acc = re.search(r"Final Validation Acc:\s+([\d\.]+)%", output)
    if m_acc:
        metrics["val_acc"] = float(m_acc.group(1))

    m_loss = re.search(r"Final Validation Loss:\s+([\d\.]+)", output)
    if m_loss:
        metrics["val_loss"] = float(m_loss.group(1))

    return metrics


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    root_dir = src_dir.parent
    default_output = root_dir / "docs" / "benchmark_results.md"

    parser = argparse.ArgumentParser(description="Run complete CST435 scalability benchmark suite")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs per benchmark run (default: 1)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "mlp"])
    parser.add_argument("--backend", type=str, default="ddp", choices=["ddp", "mpi"], help="Parallel backend (default: ddp)")
    parser.add_argument("--process-list", type=int, nargs="+", default=[1, 2, 4, 8], help="Worker counts to benchmark")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to MNIST raw dataset directory (optional)")
    parser.add_argument("--output-file", type=str, default=str(default_output), help="Markdown results output file")
    args = parser.parse_args()

    python_exe = sys.executable

    if args.backend == "mpi" and shutil.which("mpirun") is None:
        print("Error: 'mpirun' not found in PATH. Install OpenMPI or run inside the Docker container.")
        sys.exit(1)

    print("=" * 80)
    print(f" CST435 SCALABILITY BENCHMARK SUITE")
    print(f" Python:       {python_exe}")
    print(f" Source Dir:   {src_dir}")
    print(f" Backend:      {args.backend.upper()}")
    print(f" Model:        {args.model.upper()}")
    print(f" Epochs:       {args.epochs}")
    print(f" Batch Size:   {args.batch_size}")
    print(f" Worker Ranks: {args.process_list}")
    print("=" * 80)

    results = []
    data_dir_args = ["--data-dir", args.data_dir] if args.data_dir else []

    # 1. Run Sequential Baseline
    print("\n>>> Running Sequential Baseline (Single Thread, p=1)...")
    seq_cmd = [
        python_exe,
        str(src_dir / "train_sequential.py"),
        "--model", args.model,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        *data_dir_args,
    ]
    ret, seq_out = run_command(seq_cmd)
    if ret != 0:
        print("Sequential baseline failed:\n", seq_out)
        sys.exit(1)

    seq_metrics = parse_output(seq_out)
    t_seq = seq_metrics["sync_time"]
    print(f"--> Sequential Baseline Time (T_1): {t_seq:.4f}s | Val Acc: {seq_metrics['val_acc']}%")

    results.append({
        "mode": "Sequential (1 Thread)",
        "p": 1,
        "time": t_seq,
        "epoch_time": seq_metrics["epoch_time"],
        "throughput": seq_metrics["throughput"],
        "val_acc": seq_metrics["val_acc"],
        "speedup": 1.000,
        "efficiency": 100.0,
    })

    # 2. Run Parallel Benchmarks for each p
    is_root = getattr(os, "geteuid", lambda: -1)() == 0
    for p in args.process_list:
        print(f"\n>>> Running Parallel {args.backend.upper()} (p = {p} Workers)...")
        if args.backend == "mpi":
            par_cmd = ["mpirun"]
            if is_root:
                par_cmd.append("--allow-run-as-root")
            par_cmd.extend([
                "--oversubscribe",
                "-np", str(p),
                python_exe,
                str(src_dir / "train_mpi.py"),
                "--model", args.model,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                *data_dir_args,
            ])
        else:
            par_cmd = [
                python_exe,
                str(src_dir / "train_parallel.py"),
                "-p", str(p),
                "--model", args.model,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                *data_dir_args,
            ]
        ret, par_out = run_command(par_cmd)
        if ret != 0:
            print(f"Parallel run with p={p} failed:\n", par_out)
            continue

        par_metrics = parse_output(par_out)
        t_p = par_metrics["sync_time"]
        speedup = t_seq / t_p if (t_p and t_seq) else 0.0
        efficiency = (speedup / p) * 100.0 if p > 0 else 0.0

        print(f"--> Parallel (p={p}) Time (T_{p}): {t_p:.4f}s | Speedup: {speedup:.3f}x | Efficiency: {efficiency:.1f}%")

        results.append({
            "mode": f"{args.backend.upper()} Parallel (p={p})",
            "p": p,
            "time": t_p,
            "epoch_time": par_metrics["epoch_time"],
            "compute_time": par_metrics["compute_time"],
            "comm_time": par_metrics["comm_time"],
            "comm_overhead_pct": par_metrics["comm_overhead_pct"],
            "samples_per_rank": par_metrics["samples_per_rank"],
            "local_batch_size": par_metrics["local_batch_size"],
            "throughput": par_metrics["throughput"],
            "val_acc": par_metrics["val_acc"],
            "speedup": speedup,
            "efficiency": efficiency,
        })

    # 3. Print Markdown Table & Save to File
    lines = []
    lines.append("# CST435 Parallel Processing - Data Parallelism Scalability Benchmark Results\n")
    lines.append(f"**Backend**: {args.backend.upper()} | **Strategy**: Data Parallelism (SPMD) | **Model**: {args.model.upper()} | **Epochs**: {args.epochs} | **Global Batch Size**: {args.batch_size}  \n")
    lines.append("| Process Count ($p$) | Execution Time $T_p$ (s) | Epoch Time (s) | Throughput (img/s) | Speedup $S_p$ | Efficiency $E_p$ (%) | Val Acc (%) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for r in results:
        p_label = f"Seq (1 thread)" if r["mode"].startswith("Sequential") else str(r["p"])
        t_val = f"{r['time']:.2f}" if r["time"] else "N/A"
        ep_val = f"{r['epoch_time']:.2f}" if r["epoch_time"] else "N/A"
        tp_val = f"{r['throughput']:.1f}" if r["throughput"] else "N/A"
        sp_val = f"{r['speedup']:.3f}x"
        eff_val = f"{r['efficiency']:.1f}%"
        acc_val = f"{r['val_acc']:.2f}%" if r["val_acc"] else "N/A"
        lines.append(f"| {p_label} | {t_val} | {ep_val} | {tp_val} | {sp_val} | {eff_val} | {acc_val} |")

    dp_rows = [r for r in results if not r["mode"].startswith("Sequential") and r.get("comm_time") is not None]
    if dp_rows:
        lines.append("")
        lines.append("## Data Parallelism Breakdown (Dataset Sharding & MPI Allreduce Communication)\n")
        lines.append("| Ranks ($p$) | Samples / Rank ($N/p$) | Local Batch ($B/p$) | Compute Time (s) | MPI Allreduce Comm (s) | Comm Overhead (%) |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in dp_rows:
            spr_val = f"{r['samples_per_rank']:,}" if r.get("samples_per_rank") is not None else "N/A"
            lbs_val = str(r["local_batch_size"]) if r.get("local_batch_size") is not None else "N/A"
            comp_val = f"{r['compute_time']:.2f}" if r.get("compute_time") is not None else "N/A"
            comm_val = f"{r['comm_time']:.2f}" if r.get("comm_time") is not None else "N/A"
            ovh_val = f"{r['comm_overhead_pct']:.1f}%" if r.get("comm_overhead_pct") is not None else "N/A"
            lines.append(f"| {r['p']} | {spr_val} | {lbs_val} | {comp_val} | {comm_val} | {ovh_val} |")

    table_md = "\n".join(lines)
    print("\n" + "=" * 80)
    print(" FINAL SCALABILITY BENCHMARK TABLE")
    print("=" * 80)
    print(table_md)
    print("=" * 80)

    Path(args.output_file).write_text(table_md, encoding="utf-8")
    print(f"\nMarkdown table saved to: {args.output_file}")


if __name__ == "__main__":
    main()

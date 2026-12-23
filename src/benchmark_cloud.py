"""2x2 Cloud VM Scalability Benchmark Suite (1 VM vs. 2 VMs x Small vs. Big Data).

CST435 Parallel and Cloud Computing - Assignment 2 (Dr Chan's Requirements)

Runs 4 configurations on identical cloud VMs (e.g., Google Cloud Compute Engine):
  Run 1: 1 VM  | Small data (10,000 MNIST images)
  Run 2: 2 VMs | Small data (10,000 MNIST images)
  Run 3: 1 VM  | Big data   (60,000 MNIST images)
  Run 4: 2 VMs | Big data   (60,000 MNIST images)

Each configuration is repeated N times (default: 3) and summarized by median:
  - Total time, Compute time, MPI communication time, Comm overhead (%)
  - Throughput (samples/sec), Validation accuracy (%)
  - Speedup = T_1VM / T_2VM, Efficiency = (Speedup / 2) * 100%

Exports:
  - docs/cloud_benchmark_results.md
  - docs/cloud_benchmark_raw.json
  - figures/cloud_scalability_comparison.png
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import parse_output


def configure_ssh_port(worker_ip: str, ssh_port: int) -> None:
    """Configure /root/.ssh/config with the worker SSH port (works across OpenMPI 4.x and 5.x/PRRTE)."""
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = ssh_dir / "config"
    existing = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    marker = f"# cst435-worker-{worker_ip}"
    if marker not in existing:
        block = (
            f"\n{marker}\n"
            f"Host {worker_ip}\n"
            f"    Port {ssh_port}\n"
            f"    StrictHostKeyChecking no\n"
            f"    UserKnownHostsFile /dev/null\n"
            f"    LogLevel ERROR\n"
        )
        cfg_path.write_text(existing + block, encoding="utf-8")
        try:
            os.chmod(cfg_path, 0o600)
        except OSError:
            pass


def wait_for_worker_ssh(worker_ip: str, ssh_port: int, timeout: float = 25.0) -> None:
    """Verify the remote worker container SSH daemon is reachable."""
    print(f"Checking worker SSH at {worker_ip}:{ssh_port} ...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((worker_ip, ssh_port), timeout=2.0):
                print(f"Worker {worker_ip}:{ssh_port} is reachable.")
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(
        f"Cannot reach worker container at {worker_ip}:{ssh_port}. "
        f"Ensure worker container is running with '/usr/sbin/sshd -D -p {ssh_port}' "
        f"and GCP VPC internal firewall allows traffic."
    )


def verify_two_node_mpi(worker_ip: str) -> None:
    """Verify mpirun actually executes across both local master and remote worker VM."""
    local_host = socket.gethostname()
    is_root = getattr(os, "geteuid", lambda: -1)() == 0
    cmd = ["mpirun"]
    if is_root:
        cmd.append("--allow-run-as-root")
    cmd.extend([
        "--oversubscribe",
        "--map-by", "ppr:1:node",
        "--mca", "btl_tcp_if_exclude", "lo,docker0",
        "--host", f"{local_host}:1,{worker_ip}:1",
        "-np", "2",
        "hostname",
    ])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"2-node MPI preflight failed:\n{res.stdout}")
    hosts_seen = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    unique_hosts = set(hosts_seen)
    print(f"2-node MPI preflight hosts: {hosts_seen}")
    if len(unique_hosts) < 2:
        raise RuntimeError(
            f"MPI preflight did NOT span 2 distinct machines! Saw only: {hosts_seen}. "
            f"Check SSH connectivity to {worker_ip} and --map-by ppr:1:node."
        )


def run_once(
    python_exe: str,
    script_path: Path,
    num_machines: int,
    max_samples: int,
    args: argparse.Namespace,
) -> dict:
    """Execute one MPI training run on 1 VM or 2 VMs and return parsed metrics."""
    is_root = getattr(os, "geteuid", lambda: -1)() == 0
    total_ranks = num_machines * args.workers_per_node

    cmd = ["mpirun"]
    if is_root:
        cmd.append("--allow-run-as-root")
    cmd.append("--oversubscribe")

    if num_machines == 2:
        local_host = socket.gethostname()
        host_spec = f"{local_host}:{args.workers_per_node},{args.worker_ip}:{args.workers_per_node}"
        cmd.extend([
            "--map-by", f"ppr:{args.workers_per_node}:node",
            "--mca", "btl_tcp_if_exclude", "lo,docker0",
            "-x", "PATH",
            "-x", "MNIST_DATA_DIR",
            "-x", "KAGGLEHUB_CACHE",
            "-x", "OMP_NUM_THREADS=1",
            "-x", "MKL_NUM_THREADS=1",
            "-x", "OPENBLAS_NUM_THREADS=1",
            "--host", host_spec,
        ])

    cmd.extend([
        "-np", str(total_ranks),
        python_exe,
        str(script_path),
        "--model", args.model,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--seed", str(args.seed),
        "--max-samples", str(max_samples),
    ])

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"MPI run failed ({' '.join(cmd)}):\n{result.stdout}")

    metrics = parse_output(result.stdout)
    if metrics["sync_time"] is None:
        raise RuntimeError(f"Failed to parse metrics from output:\n{result.stdout}")
    return metrics


def summarize_repeats(trials: list[dict]) -> dict:
    """Compute medians across repeated trials."""
    def med(key: str) -> float:
        vals = [t[key] for t in trials if t.get(key) is not None]
        return float(statistics.median(vals)) if vals else 0.0

    return {
        "sync_time": med("sync_time"),
        "epoch_time": med("epoch_time"),
        "compute_time": med("compute_time"),
        "comm_time": med("comm_time"),
        "comm_overhead_pct": med("comm_overhead_pct"),
        "throughput": med("throughput"),
        "val_acc": med("val_acc"),
        "trials": trials,
    }


def generate_cloud_chart(summary: dict, out_path: Path) -> None:
    """Generate 2-panel 300-DPI chart: (A) 1 VM vs 2 VMs Breakdown, (B) Small vs Big Speedup."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "figure.titlesize": 15,
        "figure.titleweight": "bold",
    })

    order = [
        ("small_1vm", "Small (10k)\n1 VM"),
        ("small_2vm", "Small (10k)\n2 VMs"),
        ("big_1vm", "Big (60k)\n1 VM"),
        ("big_2vm", "Big (60k)\n2 VMs"),
    ]
    x = np.arange(len(order))
    labels = [lbl for _, lbl in order]
    comp = np.array([summary[k]["compute_time"] for k, _ in order], dtype=float)
    comm = np.array([summary[k]["comm_time"] for k, _ in order], dtype=float)
    total = np.array([summary[k]["sync_time"] for k, _ in order], dtype=float)
    other = np.maximum(0.0, total - (comp + comm))
    comm_pct = np.array([summary[k]["comm_overhead_pct"] for k, _ in order], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

    # Panel A: Compute vs MPI Comm Breakdown across 2x2 Matrix
    w = 0.55
    ax1.bar(x, comp, width=w, color="#2c3e50", label="Local Compute (Fwd + Bwd + Step)")
    ax1.bar(x, comm, bottom=comp, width=w, color="#e74c3c", label="MPI Allreduce Communication")
    ax1.bar(x, other, bottom=comp + comm, width=w, color="#95a5a6", label="Validation & Sync Overhead")

    for i, (t_val, pct) in enumerate(zip(total, comm_pct)):
        ax1.annotate(
            f"{t_val:.1f}s\n({pct:.1f}% comm)",
            (i, t_val),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#2c3e50",
        )

    ax1.set_title("A. Median Execution Time: 1 VM vs. 2 VMs (Small vs. Big Data)")
    ax1.set_ylabel("Median Total Time (seconds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, float(total.max()) * 1.32)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper left", fontsize=9)

    # Panel B: Speedup & Parallel Efficiency (Small vs Big Data on 2 VMs)
    sp_small = summary["scaling"]["small"]["speedup"]
    eff_small = summary["scaling"]["small"]["efficiency_pct"]
    sp_big = summary["scaling"]["big"]["speedup"]
    eff_big = summary["scaling"]["big"]["efficiency_pct"]

    x2 = np.arange(2)
    speedups = [sp_small, sp_big]
    effs = [eff_small, eff_big]
    colors = ["#e67e22", "#27ae60"]

    bars = ax2.bar(x2, speedups, width=0.48, color=colors)
    ax2.axhline(2.0, linestyle="--", color="#7f8c8d", linewidth=1.8, label="Ideal 2-Machine Speedup (2.00x)")
    ax2.axhline(1.0, linestyle=":", color="#c0392b", linewidth=1.5, label="No Speedup Baseline (1.00x)")

    for bar, sp, eff in zip(bars, speedups, effs):
        ax2.annotate(
            f"{sp:.2f}x\n({eff:.1f}% eff)",
            (bar.get_x() + bar.get_width() / 2, sp),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#2c3e50",
        )

    ax2.set_title("B. 2-Machine Speedup & Efficiency: Small vs. Big Dataset")
    ax2.set_ylabel("Speedup ($T_{1\\text{ VM}} / T_{2\\text{ VMs}}$)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Small Data\n(10,000 images)", "Big Data\n(60,000 images)"], fontsize=10)
    ax2.set_ylim(0, max(2.35, max(speedups) * 1.3))
    ax2.legend(
        handles=[
            Patch(facecolor="#e67e22", label="Small Dataset (10k)"),
            Patch(facecolor="#27ae60", label="Big Dataset (60k)"),
            plt.Line2D([0], [0], linestyle="--", color="#7f8c8d", lw=1.8, label="Ideal 2-VM Speedup (2.00x)"),
            plt.Line2D([0], [0], linestyle=":", color="#c0392b", lw=1.5, label="Baseline (1.00x)"),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        loc="upper left",
        fontsize=8.8,
    )

    fig.suptitle("CST435 Assignment 2: Google Cloud 2-VM MPI Data-Parallel Scalability", y=0.98)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    root_dir = src_dir.parent

    parser = argparse.ArgumentParser(
        description="Run 2x2 Google Cloud VM MPI benchmark (1 VM vs 2 VMs x Small vs Big data)"
    )
    parser.add_argument("--master-ip", type=str, required=True, help="Master VM internal/private IP")
    parser.add_argument("--worker-ip", type=str, required=True, help="Worker VM internal/private IP")
    parser.add_argument("--workers-per-node", type=int, default=2, help="MPI ranks per VM (default: 2)")
    parser.add_argument("--ssh-port", type=int, default=2222, help="Container SSH port on worker VM (default: 2222)")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per configuration for median (default: 3)")
    parser.add_argument("--small-samples", type=int, default=10000, help="Small dataset size (default: 10000)")
    parser.add_argument("--big-samples", type=int, default=60000, help="Big dataset size (default: 60000)")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs per run (default: 1)")
    parser.add_argument("--batch-size", type=int, default=128, help="Global batch size (default: 128)")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "mlp"])
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-md", type=str, default=str(root_dir / "docs" / "cloud_benchmark_results.md"))
    parser.add_argument("--output-json", type=str, default=str(root_dir / "docs" / "cloud_benchmark_raw.json"))
    parser.add_argument("--output-fig", type=str, default=str(root_dir / "figures" / "cloud_scalability_comparison.png"))
    args = parser.parse_args()

    if shutil.which("mpirun") is None:
        print("Error: 'mpirun' not found in PATH.")
        sys.exit(1)

    configure_ssh_port(args.worker_ip, args.ssh_port)
    wait_for_worker_ssh(args.worker_ip, args.ssh_port)
    verify_two_node_mpi(args.worker_ip)

    python_exe = sys.executable
    train_script = src_dir / "train_mpi.py"

    configs = [
        ("small_1vm", "Run 1", 1, args.small_samples, f"Small ({args.small_samples:,})"),
        ("small_2vm", "Run 2", 2, args.small_samples, f"Small ({args.small_samples:,})"),
        ("big_1vm", "Run 3", 1, args.big_samples, f"Big ({args.big_samples:,})"),
        ("big_2vm", "Run 4", 2, args.big_samples, f"Big ({args.big_samples:,})"),
    ]

    print("=" * 82)
    print(" CST435 GOOGLE CLOUD 2-VM MPI DATA-PARALLEL BENCHMARK (2x2 MATRIX)")
    print(f" Master VM: {args.master_ip} | Worker VM: {args.worker_ip} (SSH:{args.ssh_port})")
    print(f" Workers/VM: {args.workers_per_node} (1 VM = {args.workers_per_node} ranks, 2 VMs = {args.workers_per_node * 2} ranks)")
    print(f" Model: {args.model.upper()} | Epochs: {args.epochs} | Global Batch: {args.batch_size} | Repeats: {args.repeats}")
    print("=" * 82)

    summary: dict = {
        "config": {
            "master_ip": args.master_ip,
            "worker_ip": args.worker_ip,
            "workers_per_node": args.workers_per_node,
            "repeats": args.repeats,
            "small_samples": args.small_samples,
            "big_samples": args.big_samples,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "model": args.model,
            "lr": args.lr,
            "seed": args.seed,
        }
    }

    for key, run_id, num_vms, n_samples, ds_label in configs:
        trials = []
        total_ranks = num_vms * args.workers_per_node
        print(f"\n>>> {run_id}: {num_vms} VM(s) ({total_ranks} ranks) | {ds_label} | {args.repeats} repeats")
        for r in range(1, args.repeats + 1):
            m = run_once(python_exe, train_script, num_vms, n_samples, args)
            trials.append(m)
            print(
                f"    [Repeat {r}/{args.repeats}] Total: {m['sync_time']:.2f}s | "
                f"Compute: {m['compute_time']:.2f}s | Comm: {m['comm_time']:.2f}s ({m['comm_overhead_pct']:.1f}%) | "
                f"Throughput: {m['throughput']:.1f} img/s | Val Acc: {m['val_acc']:.2f}%"
            )
        med = summarize_repeats(trials)
        summary[key] = med
        print(
            f"--> Median {run_id}: Total={med['sync_time']:.2f}s | "
            f"Compute={med['compute_time']:.2f}s | Comm={med['comm_time']:.2f}s ({med['comm_overhead_pct']:.1f}%) | "
            f"Throughput={med['throughput']:.1f} img/s | Val Acc={med['val_acc']:.2f}%"
        )

    sp_small = summary["small_1vm"]["sync_time"] / summary["small_2vm"]["sync_time"]
    eff_small = (sp_small / 2.0) * 100.0
    sp_big = summary["big_1vm"]["sync_time"] / summary["big_2vm"]["sync_time"]
    eff_big = (sp_big / 2.0) * 100.0

    summary["scaling"] = {
        "small": {"speedup": sp_small, "efficiency_pct": eff_small},
        "big": {"speedup": sp_big, "efficiency_pct": eff_big},
    }

    # Save raw JSON
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save Markdown summary
    lines = [
        "# CST435 Assignment 2 - Google Cloud 2-VM Scalability Results (Median of 3 Repeats)\n",
        f"**Backend**: MPI (`mpi4py` / OpenMPI) | **Model**: {args.model.upper()} | **Epochs**: {args.epochs} | "
        f"**Global Batch Size**: {args.batch_size} | **Workers/VM**: {args.workers_per_node} | **Repeats**: {args.repeats}  \n",
        "## 1. Per-Run Median Metrics (1 VM vs. 2 VMs × Small vs. Big Data)\n",
        "| Run | Machines | Total Ranks | Dataset Size | Total Time (s) | Compute Time (s) | MPI Comm Time (s) | Comm Overhead (%) | Throughput (img/s) | Val Acc (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, run_id, num_vms, n_samples, ds_label in configs:
        m = summary[key]
        lines.append(
            f"| {run_id} | {num_vms} VM{'s' if num_vms > 1 else ''} | {num_vms * args.workers_per_node} | {ds_label} | "
            f"{m['sync_time']:.2f} | {m['compute_time']:.2f} | {m['comm_time']:.2f} | "
            f"{m['comm_overhead_pct']:.1f}% | {m['throughput']:.1f} | {m['val_acc']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Multi-Machine Scalability Summary (`Speedup = T_1VM / T_2VM`, `Efficiency = Speedup / 2`)\n",
        "| Dataset | 1 VM Median (s) | 2 VMs Median (s) | Speedup ($T_1 / T_2$) | Parallel Efficiency ($S / 2$) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Small ({args.small_samples:,} images)** | {summary['small_1vm']['sync_time']:.2f} | {summary['small_2vm']['sync_time']:.2f} | **{sp_small:.3f}x** | **{eff_small:.1f}%** |",
        f"| **Big ({args.big_samples:,} images)** | {summary['big_1vm']['sync_time']:.2f} | {summary['big_2vm']['sync_time']:.2f} | **{sp_big:.3f}x** | **{eff_big:.1f}%** |",
        "",
    ])

    md_text = "\n".join(lines)
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    out_fig = Path(args.output_fig)
    generate_cloud_chart(summary, out_fig)

    print("\n" + "=" * 82)
    print(md_text)
    print("=" * 82)
    print(f"Markdown saved to: {out_md}")
    print(f"Raw JSON saved to: {out_json}")
    print(f"Chart saved to:    {out_fig}")


if __name__ == "__main__":
    main()

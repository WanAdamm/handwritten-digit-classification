"""Single-Container vs. Multi-Container MPI Data-Parallel Benchmark Suite.

CST435 Parallel and Cloud Computing - Assignment 2

Compares identical MPI data-parallel MNIST CNN training workloads across:
1. Single-Container MPI: all p ranks inside one Docker container (/dev/shm shared memory).
2. Multi-Container MPI: 1 rank per Docker container across a Docker bridge TCP network.

Exports:
- docs/container_comparison.md
- figures/container_comparison.png
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import parse_output


def wait_for_ssh(hosts: list[str], port: int = 22, timeout: float = 20.0) -> None:
    """Wait until SSH daemon is accepting connections on all remote worker containers."""
    local_hostname = socket.gethostname()
    remote_hosts = [h for h in hosts if h != local_hostname and h != "localhost"]
    if not remote_hosts:
        return

    print(f"Waiting for worker SSH daemons: {', '.join(remote_hosts)} ...")
    deadline = time.time() + timeout
    pending = set(remote_hosts)
    while pending and time.time() < deadline:
        for host in list(pending):
            try:
                with socket.create_connection((host, port), timeout=1.5):
                    pending.remove(host)
            except OSError:
                pass
        if pending:
            time.sleep(0.5)

    if pending:
        raise RuntimeError(f"Timed out waiting for SSH on worker containers: {sorted(pending)}")
    print("All worker containers are reachable over SSH.")


def run_mpi_case(
    python_exe: str,
    script_path: Path,
    p: int,
    hosts: list[str] | None,
    args: argparse.Namespace,
) -> dict:
    """Run one MPI training configuration and return parsed metrics."""
    is_root = getattr(os, "geteuid", lambda: -1)() == 0
    cmd = ["mpirun"]
    if is_root:
        cmd.append("--allow-run-as-root")
    cmd.append("--oversubscribe")

    if hosts is not None:
        host_spec = ",".join(f"{h}:1" for h in hosts[:p])
        cmd.extend([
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
        "-np", str(p),
        python_exe,
        str(script_path),
        "--model", args.model,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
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
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{result.stdout}")

    metrics = parse_output(result.stdout)
    if metrics["sync_time"] is None:
        raise RuntimeError(f"Could not parse timing from output:\n{result.stdout}")
    return metrics


def generate_comparison_chart(rows: list[dict], out_path: Path) -> None:
    """Generate a 2-panel 300-DPI chart comparing Single-Container vs. Multi-Container MPI."""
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

    labels = [r["short_label"] for r in rows]
    x = np.arange(len(rows))
    comp = np.array([r["compute_time"] or 0.0 for r in rows], dtype=float)
    comm = np.array([r["comm_time"] or 0.0 for r in rows], dtype=float)
    total = np.array([r["sync_time"] for r in rows], dtype=float)
    other = np.maximum(0.0, total - (comp + comm))
    tp = np.array([r["throughput"] or 0.0 for r in rows], dtype=float)
    comm_pct = np.array([r["comm_overhead_pct"] or 0.0 for r in rows], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

    # Panel A: Stacked Execution Time Breakdown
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

    ax1.set_title("A. Execution Time & MPI Comm Breakdown")
    ax1.set_ylabel("Total Synchronized Time (seconds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, float(total.max()) * 1.32)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right", fontsize=9)

    # Panel B: Throughput Comparison
    bar_colors = ["#2980b9" if r["topology"] == "Single-Container" else "#e67e22" for r in rows]
    bars = ax2.bar(x, tp, width=w, color=bar_colors)

    for bar, tp_val, r in zip(bars, tp, rows):
        ax2.annotate(
            f"{tp_val:.0f} img/s\n({r['val_acc']:.2f}% acc)",
            (bar.get_x() + bar.get_width() / 2, tp_val),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#2c3e50",
        )

    # Legend patches for Single vs Multi
    from matplotlib.patches import Patch
    ax2.legend(
        handles=[
            Patch(facecolor="#2980b9", label="Single-Container (/dev/shm)"),
            Patch(facecolor="#e67e22", label="Multi-Container (Docker TCP Bridge)"),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        loc="upper right",
        fontsize=9,
    )
    ax2.set_title("B. Data-Parallel Training Throughput")
    ax2.set_ylabel("Throughput (images / second)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, float(tp.max()) * 1.28)

    fig.suptitle("CST435 Assignment 2: Single-Container vs. Multi-Container MPI Data Parallelism", y=0.98)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    root_dir = src_dir.parent

    parser = argparse.ArgumentParser(description="Compare Single-Container vs. Multi-Container MPI performance")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "mlp"])
    parser.add_argument(
        "--hosts",
        nargs="+",
        default=["mpi-master", "mpi-worker-1", "mpi-worker-2", "mpi-worker-3"],
        help="Container hostnames in the Docker MPI cluster",
    )
    parser.add_argument(
        "--rank-counts",
        type=int,
        nargs="+",
        default=[2, 4],
        help="Rank counts to compare across single vs. multi-container (default: 2 4)",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(root_dir / "docs" / "container_comparison.md"),
    )
    parser.add_argument(
        "--output-fig",
        type=str,
        default=str(root_dir / "figures" / "container_comparison.png"),
    )
    args = parser.parse_args()

    if shutil.which("mpirun") is None:
        print("Error: 'mpirun' not found in PATH.")
        sys.exit(1)

    max_p = max(args.rank_counts)
    if len(args.hosts) < max_p:
        raise ValueError(f"Need at least {max_p} hosts in --hosts, got {len(args.hosts)}")

    wait_for_ssh(args.hosts[:max_p])

    python_exe = sys.executable
    train_script = src_dir / "train_mpi.py"
    rows = []

    print("=" * 80)
    print(" CST435 SINGLE-CONTAINER vs. MULTI-CONTAINER MPI BENCHMARK")
    print(f" Model: {args.model.upper()} | Epochs: {args.epochs} | Global Batch: {args.batch_size}")
    print(f" Cluster Hosts: {', '.join(args.hosts[:max_p])}")
    print("=" * 80)

    for p in args.rank_counts:
        print(f"\n>>> [1/2] Single-Container MPI (p={p}, /dev/shm)...")
        m_single = run_mpi_case(python_exe, train_script, p, None, args)
        print(
            f"--> Single (p={p}): {m_single['sync_time']:.2f}s | "
            f"Compute: {m_single['compute_time']:.2f}s | Comm: {m_single['comm_time']:.2f}s ({m_single['comm_overhead_pct']:.1f}%) | "
            f"Throughput: {m_single['throughput']:.1f} img/s | Val Acc: {m_single['val_acc']:.2f}%"
        )
        rows.append({
            "topology": "Single-Container",
            "transport": "Shared Memory (/dev/shm)",
            "containers": 1,
            "p": p,
            "short_label": f"Single\n(1 ctr, p={p})",
            **m_single,
        })

        print(f"\n>>> [2/2] Multi-Container MPI ({p} containers, Docker Bridge TCP)...")
        m_multi = run_mpi_case(python_exe, train_script, p, args.hosts[:p], args)
        print(
            f"--> Multi  (p={p}): {m_multi['sync_time']:.2f}s | "
            f"Compute: {m_multi['compute_time']:.2f}s | Comm: {m_multi['comm_time']:.2f}s ({m_multi['comm_overhead_pct']:.1f}%) | "
            f"Throughput: {m_multi['throughput']:.1f} img/s | Val Acc: {m_multi['val_acc']:.2f}%"
        )
        rows.append({
            "topology": "Multi-Container",
            "transport": "Docker Bridge (TCP/SSH)",
            "containers": p,
            "p": p,
            "short_label": f"Multi\n({p} ctrs, p={p})",
            **m_multi,
        })

    # Write Markdown report
    lines = [
        "# CST435 Assignment 2 - Single-Container vs. Multi-Container MPI Comparison\n",
        f"**Backend**: MPI (`mpi4py` / OpenMPI) | **Strategy**: Data Parallelism (SPMD) | **Model**: {args.model.upper()} | **Epochs**: {args.epochs} | **Global Batch Size**: {args.batch_size}  \n",
        "| Topology | Containers | Ranks ($p$) | Transport | Exec Time $T_p$ (s) | Compute (s) | MPI Allreduce (s) | Comm Overhead (%) | Throughput (img/s) | Val Acc (%) |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['topology']} | {r['containers']} | {r['p']} | {r['transport']} | "
            f"{r['sync_time']:.2f} | {r['compute_time']:.2f} | {r['comm_time']:.2f} | "
            f"{r['comm_overhead_pct']:.1f}% | {r['throughput']:.1f} | {r['val_acc']:.2f}% |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    out_fig = Path(args.output_fig)
    generate_comparison_chart(rows, out_fig)

    print("\n" + "=" * 80)
    print(md_text)
    print("=" * 80)
    print(f"Comparison table saved to: {out_md}")
    print(f"Comparison figure saved to: {out_fig}")


if __name__ == "__main__":
    main()

# Docker & MPI Cross-Device Usage Guide

Run the **CST435 MNIST MPI Data-Parallel Training (`mpi4py` / OpenMPI)** benchmark suite and **Interactive Digit Drawing Web Demo** identically on **Windows (x64)**, **macOS (Intel & Apple Silicon ARM64)**, and **Linux (x64 & ARM64)**.

---

## 1. Prerequisites

- **Docker** (Docker Desktop on Windows/macOS, or Docker Engine + Compose plugin on Linux)
- Internet access on the **first run** (to pull base image, install packages, and download MNIST once into the `mnist_data` Docker volume)

Verify Docker is running:

```bash
docker --version
docker compose version
```

---

## 2. Clone & Switch to the `docker` Branch

```bash
git clone <your-repo-url>
cd handwritten-digit-classification
git checkout docker
```

---

## 3. Build the Docker Image

The [`Dockerfile`](../Dockerfile) automatically selects the CPU-only PyTorch wheel on `x86_64` and the standard PyPI wheel on `ARM64` (Apple Silicon / Linux ARM64).

```bash
docker compose build
```

Or using plain Docker:

```bash
docker build -t mnist-mpi-parallel:latest .
```

---

## 4. Run MPI Data-Parallel Training (`src/train_mpi.py`)

### Using Docker Compose (default: 4 MPI workers, 1 epoch, batch size 128)

```bash
docker compose --profile train run --rm mpi-train
```

### Custom Worker Count (`-np`), Model, or Scaling Mode

**Windows (PowerShell):**

```powershell
docker run --rm --shm-size=1g -v mnist_data:/data mnist-mpi-parallel:latest `
  mpirun --oversubscribe -np 4 python src/train_mpi.py --model cnn --epochs 1 --batch-size 128 --scaling strong
```

**macOS / Linux (bash/zsh):**

```bash
docker run --rm --shm-size=1g -v mnist_data:/data mnist-mpi-parallel:latest \
  mpirun --oversubscribe -np 4 python src/train_mpi.py --model cnn --epochs 1 --batch-size 128 --scaling strong
```

Available flags for `src/train_mpi.py`:
- `--model cnn|mlp` (default: `cnn`)
- `--epochs N` (default: `5`)
- `--batch-size B` (default: `128`)
- `--scaling strong|weak` (default: `strong`)
- `--lr FLOAT` (default: `0.001`)
- `--seed INT` (default: `42`)
- `--data-dir PATH` (optional; defaults to `MNIST_DATA_DIR` / cached `kagglehub`)
- `--save-model PATH` (optional; saves trained weights from Rank 0)

---

## 5. Run Full Scalability Benchmark & Regenerate Figures

Runs sequential baseline (`p=1`, 1 thread) + MPI parallel runs (`p ∈ {1, 2, 4, 8}`), writes results to `docs/benchmark_results.md`, and regenerates charts in `figures/`.

### Using Docker Compose (Recommended — same on all OSes)

```bash
docker compose run --rm benchmark
```

### Using Plain Docker

**Windows (PowerShell):**

```powershell
docker run --rm --shm-size=1g `
  -v "${PWD}/docs:/app/docs" `
  -v "${PWD}/figures:/app/figures" `
  -v mnist_data:/data `
  mnist-mpi-parallel:latest
```

**macOS / Linux (bash/zsh):**

```bash
docker run --rm --shm-size=1g \
  -v "$(pwd)/docs:/app/docs" \
  -v "$(pwd)/figures:/app/figures" \
  -v mnist_data:/data \
  mnist-mpi-parallel:latest
```

To customize benchmark parameters (e.g., 2 epochs or `mlp`):

```bash
docker compose run --rm benchmark \
  sh -c "python src/benchmark.py --backend mpi --model cnn --epochs 2 --batch-size 128 --process-list 1 2 4 8 && python src/plot_scalability.py"
```

---

## 6. Compare Single-Container vs. Multi-Container MPI Cluster

Runs identical MPI data-parallel training workloads (`p=2` and `p=4`) inside **1 container** (`/dev/shm` shared memory) versus **multiple containers** (`mpi-master` + `mpi-worker-1..3` communicating over Docker bridge TCP/SSH). Exports `docs/container_comparison.md` and `figures/container_comparison.png`.

```bash
# 1. Start the 3 MPI worker containers in the background
docker compose --profile cluster up -d mpi-worker-1 mpi-worker-2 mpi-worker-3

# 2. Run the single vs. multi-container comparison from mpi-master
docker compose --profile cluster run --rm mpi-master

# 3. Stop and clean up worker containers
docker compose --profile cluster down
```

---

## 7. Run the Interactive Digit Drawing Web Demo

```bash
docker compose up web-demo
```

Open **http://localhost:8000** in your browser. Press `Ctrl+C` to stop (or run `docker compose down`).

Or with plain Docker:

```bash
docker run --rm -p 8000:8000 -e HOST=0.0.0.0 mnist-mpi-parallel:latest python web_demo/app.py
```

---

## 8. Run Unit Tests Inside Docker

```bash
docker run --rm mnist-mpi-parallel:latest python -m unittest discover -s web_demo -p "test_*.py"
```

---

## 9. Cross-Device Notes

- **Dataset Caching**: On first run, Rank 0 downloads MNIST into the named Docker volume `mnist_data` (`/data/kagglehub`). Subsequent runs reuse the cache offline with zero download race conditions.
- **Pre-downloaded MNIST**: Mount a local IDX folder to `/data/mnist` (e.g., `-v /path/to/mnist:/data/mnist`). `src/dataset.py` checks `MNIST_DATA_DIR=/data/mnist` first.
- **Shared Memory (`--shm-size=1g`)**: OpenMPI uses `/dev/shm` for intra-container rank communication. Keep `--shm-size=1g` (already set in `docker-compose.yml`).
- **Low-Core Devices**: `--oversubscribe` allows testing `p=4` or `p=8` even on 2-core or 4-core machines.
- **CPU-Only Execution**: Training runs on CPU (`torch.set_num_threads(1)` per MPI rank) for consistent multi-core scalability measurements across devices without requiring a GPU.

---

## 10. Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `dockerDesktopLinuxEngine: The system cannot find the file specified` | Start **Docker Desktop** before running `docker` commands. |
| Port `8000` already in use | Override port mapping: `docker run --rm -p 8080:8000 -e HOST=0.0.0.0 mnist-mpi-parallel:latest python web_demo/app.py` |
| Code changes not reflected in container | Rebuild the image: `docker compose build` |
| Clean up cached MNIST volume | `docker volume rm handwritten-digit-classification_mnist_data` (or `docker volume rm mnist_data`) |

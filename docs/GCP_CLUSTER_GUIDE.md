# Google Cloud (GCP) 2-VM MPI Cluster Guide

Step-by-step guide to run **Dr Chan's CST435 Assignment 2** requirements on **2 identical Google Cloud Compute Engine VMs** (`1 VM vs. 2 VMs` × `10,000 vs. 60,000 MNIST images`, 3 repeats each, median reported).

---

## 1. Create 2 Identical VMs in Google Cloud

Use the same zone (`asia-southeast1-a`, Singapore), same machine type (`e2-standard-4`: 4 vCPUs, 16 GB RAM), and fixed internal IPs on the `default` VPC network (which already allows internal traffic via `default-allow-internal`).

### Option A: Using `gcloud` CLI (Fastest)

```bash
# Set your GCP project
gcloud config set project <YOUR_PROJECT_ID>

# Create VM 1 (Master) with fixed private IP 10.148.0.10
gcloud compute instances create vm-master \
  --zone=asia-southeast1-a \
  --machine-type=e2-standard-4 \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB \
  --private-network-ip=10.148.0.10

# Create VM 2 (Worker) with fixed private IP 10.148.0.11
gcloud compute instances create vm-worker \
  --zone=asia-southeast1-a \
  --machine-type=e2-standard-4 \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB \
  --private-network-ip=10.148.0.11
```

### Option B: Using Google Cloud Console (Web UI)
1. Go to **Compute Engine -> VM instances -> Create instance**.
2. Create `vm-master` and `vm-worker` with identical settings:
   - **Region / Zone**: `asia-southeast1` / `asia-southeast1-a`
   - **Machine type**: `e2-standard-4` (4 vCPU, 16 GB memory)
   - **Boot disk**: Ubuntu 24.04 LTS (x86/64), 30 GB
   - **Networking -> Network interfaces -> default -> Primary internal IPv4**: Reserve static internal IP (e.g., `10.148.0.10` for `vm-master`, `10.148.0.11` for `vm-worker`).

*(Note: Verify `VPC network -> Firewall` has `default-allow-internal` allowing all TCP/UDP within `10.128.0.0/9`. If using a custom VPC, add an ingress rule allowing TCP from your subnet CIDR.)*

---

## 2. Install Docker on Both VMs

SSH into **both** `vm-master` and `vm-worker` (via Cloud Console **SSH** button or `gcloud compute ssh vm-master --zone=asia-southeast1-a`):

```bash
sudo apt-get update
sudo apt-get install -y docker.io git
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
newgrp docker
docker --version
```

---

## 3. Build Image Once on `vm-master` and Copy to `vm-worker`

Building once and copying the image ensures **both VMs share the exact same container SSH keys** (no Docker Hub account required).

### On `vm-master`:
```bash
git clone https://github.com/WanAdamm/handwritten-digit-classification.git
cd handwritten-digit-classification
git checkout docker

docker build -t mnist-mpi-parallel:latest .
docker save mnist-mpi-parallel:latest | gzip > /tmp/mnist-mpi.tar.gz
```

### Copy the image to `vm-worker` (from your local machine using `gcloud`, or direct `scp` if SSH is set up):
**Easiest via Cloud Shell / local PC with `gcloud`:**
```bash
gcloud compute scp vm-master:/tmp/mnist-mpi.tar.gz /tmp/mnist-mpi.tar.gz --zone=asia-southeast1-a
gcloud compute scp /tmp/mnist-mpi.tar.gz vm-worker:/tmp/mnist-mpi.tar.gz --zone=asia-southeast1-a
```
*(Or if you have a Docker Hub account: `docker tag mnist-mpi-parallel:latest <user>/mnist-mpi:latest && docker push <user>/mnist-mpi:latest` on `vm-master`, then `docker pull <user>/mnist-mpi:latest && docker tag <user>/mnist-mpi:latest mnist-mpi-parallel:latest` on `vm-worker`.)*

### On `vm-worker`:
```bash
gunzip -c /tmp/mnist-mpi.tar.gz | docker load
docker images | grep mnist-mpi-parallel
```

---

## 4. Start the Worker Container on `vm-worker`

Use `--network host` so OpenMPI communicates directly over GCP's private VPC network with zero NAT overhead, and run container `sshd` on port `2222` (so it does not conflict with the VM's host SSH on port `22`):

```bash
docker run -d --rm --name mpi-worker \
  --network host \
  --shm-size=1g \
  -v mnist_data:/data \
  mnist-mpi-parallel:latest /usr/sbin/sshd -D -p 2222
```

Verify it is listening on port `2222`:
```bash
docker ps
```

---

## 5. Run the 2×2 Cloud Scalability Benchmark on `vm-master`

Replace `10.148.0.10` and `10.148.0.11` with your actual internal IPs from `hostname -I`.

```bash
cd ~/handwritten-digit-classification

docker run --rm --name mpi-master \
  --network host \
  --shm-size=1g \
  -v "${PWD}/docs:/app/docs" \
  -v "${PWD}/figures:/app/figures" \
  -v mnist_data:/data \
  mnist-mpi-parallel:latest \
  python src/benchmark_cloud.py \
    --master-ip 10.148.0.10 \
    --worker-ip 10.148.0.11 \
    --workers-per-node 2 \
    --ssh-port 2222 \
    --repeats 3 \
    --small-samples 10000 \
    --big-samples 60000 \
    --epochs 1 \
    --batch-size 128
```

### What This Automatically Runs (12 Total Runs = 4 Configs × 3 Repeats)
| Run | Machines | Ranks ($p$) | Dataset Size |
| :---: | :---: | :---: | :---: |
| **Run 1** | 1 VM (`vm-master` only) | 2 | Small (`10,000`) |
| **Run 2** | 2 VMs (`vm-master` + `vm-worker`) | 4 (2/VM) | Small (`10,000`) |
| **Run 3** | 1 VM (`vm-master` only) | 2 | Big (`60,000`) |
| **Run 4** | 2 VMs (`vm-master` + `vm-worker`) | 4 (2/VM) | Big (`60,000`) |

### Outputs Generated on `vm-master`
- `docs/cloud_benchmark_results.md` — Median tables + `Speedup = T_1VM / T_2VM` + `Efficiency = Speedup / 2`
- `docs/cloud_benchmark_raw.json` — Raw per-repeat numbers for auditability
- `figures/cloud_scalability_comparison.png` — 300-DPI 2-panel chart (1 VM vs. 2 VMs Compute/Comm + Small vs. Big Speedup)

---

## 6. Capture Proof Screenshots (Both Machines Working)

While **Run 4 (2 VMs, Big data)** is executing, open a second SSH tab on **both** `vm-master` and `vm-worker` and run:
```bash
htop
# or
docker stats --no-stream
```
Screenshot both terminals side-by-side showing CPU utilization on both `vm-master` and `vm-worker` simultaneously.

---

## 7. Download Results & Delete VMs (Save Credits!)

### Download results to your local PC:
```bash
gcloud compute scp vm-master:~/handwritten-digit-classification/docs/cloud_benchmark_results.md ./docs/ --zone=asia-southeast1-a
gcloud compute scp vm-master:~/handwritten-digit-classification/docs/cloud_benchmark_raw.json ./docs/ --zone=asia-southeast1-a
gcloud compute scp vm-master:~/handwritten-digit-classification/figures/cloud_scalability_comparison.png ./figures/ --zone=asia-southeast1-a
```

### Delete both VMs immediately after saving all results & screenshots:
```bash
gcloud compute instances delete vm-master vm-worker --zone=asia-southeast1-a --quiet
```

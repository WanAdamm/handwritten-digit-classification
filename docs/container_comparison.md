# CST435 Assignment 2 - Single-Container vs. Multi-Container MPI Comparison

**Backend**: MPI (`mpi4py` / OpenMPI) | **Strategy**: Data Parallelism (SPMD) | **Model**: CNN | **Epochs**: 1 | **Global Batch Size**: 128  

| Topology | Containers | Ranks ($p$) | Transport | Exec Time $T_p$ (s) | Compute (s) | MPI Allreduce (s) | Comm Overhead (%) | Throughput (img/s) | Val Acc (%) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Container | 1 | 2 | Shared Memory (/dev/shm) | 32.90 | 26.75 | 1.47 | 4.5% | 1823.6 | 98.45% |
| Multi-Container | 2 | 2 | Docker Bridge (TCP/SSH) | 31.92 | 25.68 | 1.40 | 4.4% | 1879.5 | 98.45% |
| Single-Container | 1 | 4 | Shared Memory (/dev/shm) | 36.00 | 24.91 | 4.68 | 13.0% | 1666.8 | 98.50% |
| Multi-Container | 4 | 4 | Docker Bridge (TCP/SSH) | 37.06 | 25.29 | 5.52 | 14.9% | 1618.8 | 98.50% |

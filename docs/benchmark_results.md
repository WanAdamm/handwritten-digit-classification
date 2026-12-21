# CST435 Parallel Processing - Data Parallelism Scalability Benchmark Results

**Backend**: MPI | **Strategy**: Data Parallelism (SPMD) | **Model**: CNN | **Epochs**: 1 | **Global Batch Size**: 128  

| Process Count ($p$) | Execution Time $T_p$ (s) | Epoch Time (s) | Throughput (img/s) | Speedup $S_p$ | Efficiency $E_p$ (%) | Val Acc (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seq (1 thread) | 35.80 | 33.43 | 1675.9 | 1.000x | 100.0% | 98.46% |
| 1 | 39.71 | 36.42 | 1510.9 | 0.902x | 90.2% | 98.42% |
| 2 | 32.77 | 28.71 | 1831.2 | 1.093x | 54.6% | 98.45% |
| 4 | 31.60 | 26.44 | 1898.5 | 1.133x | 28.3% | 98.50% |
| 8 | 47.22 | 38.41 | 1270.6 | 0.758x | 9.5% | 98.56% |

## Data Parallelism Breakdown (Dataset Sharding & MPI Allreduce Communication)

| Ranks ($p$) | Samples / Rank ($N/p$) | Local Batch ($B/p$) | Compute Time (s) | MPI Allreduce Comm (s) | Comm Overhead (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 60,000 | 128 | 35.58 | 0.43 | 1.1% |
| 2 | 30,000 | 64 | 26.84 | 1.56 | 4.8% |
| 4 | 15,000 | 32 | 21.40 | 4.68 | 14.8% |
| 8 | 7,500 | 16 | 24.75 | 12.87 | 27.3% |
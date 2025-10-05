# Parallelization Report — Sobel Edge Detection with OpenMPI

## Team Information

- **Team ID: 7**
- **Class: K-01**

### Members

| Name                | Student ID |
| ------------------- | ---------- |
| Muhammad Alfansya   | 13523005   |
| Muhammad Dicky Isra | 13523075   |
| Carlo Angkisan      | 13523091   |

## List of Contents

1. [Introduction](#1-introduction)
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
3. [Code Changes and Implementation](#3-code-changes-and-implementation)
4. [Results and Evaluation](#4-results-and-evaluation)
   - [Correctness](#41-correctness)
   - [Performance Comparison](#42-performance-comparison)
   - [Speedup and Efficiency](#43-speedup-and-efficiency)
5. [Discussion](#5-discussion)
6. [Conclusion](#6-conclusion)
7. [Additional Notes (Optional)](#7-additional-notes-optional)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)

## 1. Introduction

This assignment applies OpenMPI to parallelize a Sobel edge detection program that was originally written in serial C++ using OpenCV. The Sobel operator computes image derivatives using 3×3 convolution kernels (Gx and Gy), then combines them to obtain the gradient magnitude. The final output may be:

- raw gradient magnitude (grayscale),
- binary thresholded edges, or
- multi-level thresholding (quantization of gradient into n levels).

Goal: reduce processing time by distributing independent per-pixel computations across multiple MPI processes while preserving correctness. We separate timing into:

- Input: image load (imread) only.
- Processing: scatter → halo exchange → Sobel convolution → thresholding → gather.
- Output: image save (imwrite) only.

## 2. Theory: Parallelizable Operations

- Convolution per pixel (Sobel): Each output pixel depends only on a 3×3 neighborhood → embarrassingly parallel across pixels/rows once boundary data is available.
- Gradient magnitude & thresholding: Purely pointwise operations → fully parallelizable.
- Image I/O: Kept on rank 0. MPI does not significantly accelerate local disk I/O and adds complexity; we measure I/O separately from processing.
- Borders: With row-wise partitioning, each subdomain needs one halo row from neighbors to compute valid results at sub-block boundaries.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

- Domain decomposition: 1D row-wise split. Process r gets a contiguous chunk of rows [offset[r], offset[r]+rows[r]).
- Data distribution: MPI_Scatterv sends each process its rows (no halos).
- Halo exchange: Each process exchanges one top and one bottom row with its neighbors using MPI_Sendrecv.
- Computation: Each rank performs Sobel + thresholding on its local rows using the received halos.
- Collection: MPI_Gatherv collects the processed blocks back to rank 0.
- Timing: We report the maximum processing time across ranks (bottleneck) via MPI_Reduce(..., MPI_MAX, ...).
- Tested processes: [fill: e.g., 1 (serial), 2, 4, 8)].

### 3.2 Code Modifications

Serial loop (before):

```cpp
// Serial version (single process)
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        // compute Gx, Gy over 3x3 neighborhood
        // g = sqrt(Gx^2 + Gy^2)
        // apply thresholding mode
        out.at(x, y) = result;
    }
}
```

Parallel outline (after):

```cpp
MPI_Init(&argc, &argv);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Comm_size(MPI_COMM_WORLD, &P);

// rank 0: imread + broadcast W,H and thresholding mode/params
// all ranks: compute rows_per_rank and offsets

// Scatter local blocks (no halos)
MPI_Scatterv(root_buf, sendcounts, displs, MPI_UNSIGNED_CHAR,
             local_in,  sendcounts[rank], MPI_UNSIGNED_CHAR,
             0, MPI_COMM_WORLD);

// Build [local_rows + 2] buffer and perform halo exchange
MPI_Sendrecv(/* send top row, recv halo above */);
MPI_Sendrecv(/* send bottom row, recv halo below */);

// Local Sobel + thresholding using halos
sobel_local(local_with_halo, local_rows, W, H, global_row_offset, mode, thresholds, local_out);

// Gather back to rank 0
MPI_Gatherv(local_out, sendcounts[rank], MPI_UNSIGNED_CHAR,
            root_out,  sendcounts,       displs,
            MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

// rank 0: imwrite
MPI_Finalize();
```

Row partitioning helper:

```cpp
void compute_row_splits(int H, int P,
                        std::vector<int>& rows_per_rank,
                        std::vector<int>& row_offsets) {
    int base = H / P, rem = H % P, off = 0;
    rows_per_rank.resize(P);
    row_offsets.resize(P);
    for (int r = 0; r < P; ++r) {
        rows_per_rank[r] = base + (r < rem ? 1 : 0);
        row_offsets[r]   = off;
        off += rows_per_rank[r];
    }
}
```

Halo exchange (key part):

```cpp
const int up = rank - 1, down = rank + 1;
// exchange with 'up'
if (up >= 0)
  MPI_Sendrecv(local_in.data(), W, MPI_UNSIGNED_CHAR, up,   100,
               local_with_halo.data(), W, MPI_UNSIGNED_CHAR, up,   101,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
// exchange with 'down'
if (down < P)
  MPI_Sendrecv(local_in.data()+(local_rows-1)*W, W, MPI_UNSIGNED_CHAR, down, 101,
               local_with_halo.data()+(local_rows+1)*W, W, MPI_UNSIGNED_CHAR, down, 100,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
```

Multi-level thresholding (mode = 2):

```cpp
// thresholds = {t1, t2, ..., t_{n-1}} ; levels = n discrete gray levels
int idx = 0; while (idx < thresholds.size() && g > thresholds[idx]) idx++;
outv = (unsigned char) levels[idx]; // levels[i] = 255*i/(n-1)
```

Timing policy (important for fair comparison):

- Input: imread only (rank 0).
- Processing: Scatter + halos + Sobel + threshold + Gather (all ranks).
- Output: imwrite only (rank 0).
- Processing time reported: max(rank_times) across ranks.

## 4. Results and Evaluation

### 4.1 Correctness

The parallel output should match the serial output (allowing for border handling to be identical).

> TODO: Insert example images showing input, serial output, and parallel output side by side for visual verification.

| Input Image                       | mode | Serial Output                           | Parallel Output                 |
| --------------------------------- | ---- | --------------------------------------- | ------------------------------- |
| ![input](../test_cases/birds.jpg) | 0    | ![serial](../serial/output/birds-0.jpg) | ![parallel](output/birds-0.jpg) |

### 4.2 Performance Comparison

#### Serial Version

| Image Name | mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 0    | 4               | 6                    | 1                | 59              |
| birds.jpg  | 1    | 2               | 5                    | 1                | 57              |
| birds.jpg  | 64   | 2               | 31                   | 1                | 82              |
| fish.jpg   | 0    | 108             | 591                  | 78               | 829             |
| fish.jpg   | 1    | 128             | 623                  | 63               | 867             |
| fish.jpg   | 64   | 114             | 3369                 | 95               | 3641            |
| lion.jpg   | 0    | 8               | 61                   | 30               | 130             |
| lion.jpg   | 1    | 8               | 64                   | 9                | 140             |
| lion.jpg   | 64   | 88              | 362                  | 9                | 428             |
| snake.jpg  | 0    | 10              | 62                   | 12               | 134             |
| snake.jpg  | 1    | 10              | 65                   | 13               | 139             |
| snake.jpg  | 64   | 10              | 395                  | 10               | 466             |
| view.jpg   | 0    | 20              | 144                  | 23               | 237             |
| view.jpg   | 1    | 23              | 146                  | 19               | 252             |
| view.jpg   | 64   | 20              | 824                  | 23               | 916             |

#### Parallel Version

| Image Name | mode | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | ----------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 0    | 2           |                 |                      |                  |                 |
| birds.jpg  | 0    | 3           |                 |                      |                  |                 |
| birds.jpg  | 0    | 4           |                 |                      |                  |                 |

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes

| Image | p   | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup S_p | Efficiency E_p |
| ----- | --- | ----------------- | ------------------- | ----------- | -------------- |
| img1  | 2   |                   |                     |             |                |
| img1  | 4   |                   |                     |             |                |
| img1  | 8   |                   |                     |             |                |

## 5. Discussion

- What worked well: Row-wise decomposition with halo exchange is simple and effective; using MPI_Sendrecv avoids deadlocks; MPI_Scatterv/Gatherv supports non-even splits.

- Challenges:

  - Ensuring correct halo rows and border handling.
  - Balancing communication vs computation for small images (overhead can dominate).
  - Using the max processing time across ranks to reflect the bottleneck.

- Overheads observed: Scatter/Gather and halo exchanges add latency; speedup is better for larger images (more computation per message).

## 6. Conclusion

- MPI parallelization of Sobel is effective for moderate to large images.
- Performance improves with more processes until communication overhead starts to dominate.
- The chosen design cleanly separates I/O and compute, ensuring fair timing and reproducibility.

## 7. Additional Notes (Optional)

- Possible improvements:

  - 2D tiling (blocks) to improve cache locality for very wide images.
  - Overlap communication with computation (nonblocking MPI_Irecv/Isend).
  - Hybrid MPI + OpenMP inside each rank for multi-core nodes.

- Input size matters: very small images may not benefit due to fixed MPI overheads.

## 8. References

- [IF3230 Sistem Paralel dan Terdistribusi paralel programming model: distributed memory](https://cdn-edunex.itb.ac.id/38097-Parallel-and-Distributed-Systems-Parallel-Class/73155-Distributed-Memory-System/1643769784185_IF3230-03-DistributedMemory-2022.pdf)
- [SOBEL EDGE DETECTION IN DIGITAL IMAGE PROCESSING SOLVED EXAMPLE](https://www.youtube.com/watch?v=Yz7h9L4gecQ)
- [OpenCV Documentation](https://docs.opencv.org/4.x/index.html)
- [OpenMPI Documentation](https://www-lb.open-mpi.org/doc/v4.1/)

## 9. How to Run

### Requirements

- Linux OS/WSL
- OpenCV 4+
- OpenMPI
- All VMs properly set up

### Build

```bash
./deploy.sh
```

### Run

ssh to master node, then run:

```bash
mpirun -n <num_processes> --hostfile hosts.txt \
  --mca oob_tcp_if_include 192.168.56.0/24 \
  --mca btl_tcp_if_include 192.168.56.0/24 \
 ./mpi <mode> <input_image> <output_image> [<thresholds...>] > output.txt
```

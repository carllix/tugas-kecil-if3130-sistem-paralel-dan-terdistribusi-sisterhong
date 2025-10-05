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

| Input Image                       | mode | Serial Output                            | Parallel Output                                 |
| --------------------------------- | ---- | ---------------------------------------- | ----------------------------------------------- |
| ![input](../test_cases/birds.jpg) | 0    | ![serial](../serial/output/birds-0.jpg)  | ![parallel](output-mpi/birds/birds-m0-np2.jpg)  |
| ![input](../test_cases/birds.jpg) | 1    | ![serial](../serial/output/birds-1.jpg)  | ![parallel](output-mpi/birds/birds-m1-np2.jpg)  |
| ![input](../test_cases/birds.jpg) | 64   | ![serial](../serial/output/birds-64.jpg) | ![parallel](output-mpi/birds/birds-m64-np2.jpg) |
| ![input](../test_cases/fish.jpg)  | 0    | ![serial](../serial/output/fish-0.jpg)   | ![parallel](output-mpi/fish/fish-m0-np2.jpg)    |
| ![input](../test_cases/fish.jpg)  | 1    | ![serial](../serial/output/fish-1.jpg)   | ![parallel](output-mpi/fish/fish-m1-np2.jpg)    |
| ![input](../test_cases/fish.jpg)  | 64   | ![serial](../serial/output/fish-64.jpg)  | ![parallel](output-mpi/fish/fish-m64-np2.jpg)   |
| ![input](../test_cases/lion.jpg)  | 0    | ![serial](../serial/output/lion-0.jpg)   | ![parallel](output-mpi/lion/lion-m0-np2.jpg)    |
| ![input](../test_cases/lion.jpg)  | 1    | ![serial](../serial/output/lion-1.jpg)   | ![parallel](output-mpi/lion/lion-m1-np2.jpg)    |
| ![input](../test_cases/lion.jpg)  | 64   | ![serial](../serial/output/lion-64.jpg)  | ![parallel](output-mpi/lion/lion-m64-np2.jpg)   |
| ![input](../test_cases/snake.jpg) | 0    | ![serial](../serial/output/snake-0.jpg)  | ![parallel](output-mpi/snake/snake-m0-np2.jpg)  |
| ![input](../test_cases/snake.jpg) | 1    | ![serial](../serial/output/snake-1.jpg)  | ![parallel](output-mpi/snake/snake-m1-np2.jpg)  |
| ![input](../test_cases/snake.jpg) | 64   | ![serial](../serial/output/snake-64.jpg) | ![parallel](output-mpi/snake/snake-m64-np2.jpg) |
| ![input](../test_cases/view.jpg)  | 0    | ![serial](../serial/output/view-0.jpg)   | ![parallel](output-mpi/view/view-m0-np2.jpg)    |
| ![input](../test_cases/view.jpg)  | 1    | ![serial](../serial/output/view-1.jpg)   | ![parallel](output-mpi/view/view-m1-np2.jpg)    |
| ![input](../test_cases/view.jpg)  | 64   | ![serial](../serial/output/view-64.jpg)  | ![parallel](output-mpi/view/view-m64-np2.jpg)   |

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
| birds.jpg  | 0    | 2           | 3               | 10                   | 1                | 1390            |
| birds.jpg  | 0    | 3           | 3               | 9                    | 1                | 820             |
| birds.jpg  | 0    | 4           | 3               | 14                   | 1                | 810             |
| birds.jpg  | 1    | 2           | 2               | 7                    | 1                | 810             |
| birds.jpg  | 1    | 3           | 3               | 9                    | 1                | 830             |
| birds.jpg  | 1    | 4           | 3               | 17                   | 1                | 810             |
| birds.jpg  | 64   | 2           | 3               | 13                   | 0                | 1800            |
| birds.jpg  | 64   | 3           | 4               | 13                   | 0                | 1610            |
| birds.jpg  | 64   | 4           | 2               | 15                   | 2                | 1520            |
| fish.jpg   | 0    | 2           | 215             | 518                  | 99               | 1630            |
| fish.jpg   | 0    | 3           | 126             | 410                  | 81               | 1410            |
| fish.jpg   | 0    | 4           | 117             | 378                  | 84               | 1380            |
| fish.jpg   | 1    | 2           | 145             | 505                  | 79               | 1500            |
| fish.jpg   | 1    | 3           | 117             | 408                  | 68               | 1400            |
| fish.jpg   | 1    | 4           | 121             | 518                  | 71               | 1500            |
| fish.jpg   | 64   | 2           | 153             | 753                  | 103              | 1800            |
| fish.jpg   | 64   | 3           | 151             | 562                  | 86               | 1610            |
| fish.jpg   | 64   | 4           | 164             | 436                  | 87               | 1520            |
| lion.jpg   | 0    | 2           | 11              | 66                   | 10               | 870             |
| lion.jpg   | 0    | 3           | 11              | 54                   | 8                | 880             |
| lion.jpg   | 0    | 4           | 10              | 58                   | 10               | 880             |
| lion.jpg   | 1    | 2           | 7               | 71                   | 8                | 910             |
| lion.jpg   | 1    | 3           | 12              | 61                   | 9                | 920             |
| lion.jpg   | 1    | 4           | 11              | 70                   | 8                | 910             |
| lion.jpg   | 64   | 2           | 11              | 109                  | 8                | 960             |
| lion.jpg   | 64   | 3           | 12              | 93                   | 12               | 960             |
| lion.jpg   | 64   | 4           | 11              | 78                   | 9                | 1070            |
| snake.jpg  | 0    | 2           | 17              | 84                   | 14               | 1030            |
| snake.jpg  | 0    | 3           | 16              | 66                   | 10               | 1110            |
| snake.jpg  | 0    | 4           | 16              | 61                   | 13               | 990             |
| snake.jpg  | 1    | 2           | 16              | 75                   | 12               | 940             |
| snake.jpg  | 1    | 3           | 14              | 68                   | 10               | 990             |
| snake.jpg  | 1    | 4           | 12              | 65                   | 12               | 970             |
| snake.jpg  | 64   | 2           | 15              | 145                  | 19               | 1050            |
| snake.jpg  | 64   | 3           | 14              | 116                  | 14               | 1070            |
| snake.jpg  | 64   | 4           | 15              | 123                  | 12               | 1070            |
| view.jpg   | 0    | 2           | 28              | 175                  | 25               | 1120            |
| view.jpg   | 0    | 3           | 23              | 127                  | 23               | 1060            |
| view.jpg   | 0    | 4           | 35              | 188                  | 27               | 1110            |
| view.jpg   | 1    | 2           | 29              | 158                  | 28               | 1110            |
| view.jpg   | 1    | 3           | 20              | 132                  | 17               | 1030            |
| view.jpg   | 1    | 4           | 35              | 111                  | 18               | 1040            |
| view.jpg   | 64   | 2           | 20              | 208                  | 18               | 1040            |
| view.jpg   | 64   | 3           | 23              | 174                  | 19               | 1040            |
| view.jpg   | 64   | 4           | 28              | 291                  | 27               | 1600            |

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes

Tentu, ini adalah tabel **Speedup and Efficiency** lengkap yang telah dihitung dan diformat dalam gaya Markdown, siap untuk dimasukkan ke dalam dokumen seperti README.md.

Tabel ini berisi $45$ kombinasi data dan menggunakan rumus yang Anda berikan:
* $\text{Speedup} (\text{S}_p) = \text{Serial Time} / \text{Parallel Time}$
* $\text{Efficiency} (\text{E}_p) = \text{Speedup} / \text{Number of Processes}$

## 4.3 Speedup and Efficiency

| Image | mode | p | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup $\text{S}_p$ | Efficiency $\text{E}_p$ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| birds.jpg | 0 | 2 | 59 | 1390 | 0.0424 | 0.0212 |
| birds.jpg | 0 | 3 | 59 | 820 | 0.0720 | 0.0240 |
| birds.jpg | 0 | 4 | 59 | 810 | 0.0728 | 0.0182 |
| birds.jpg | 1 | 2 | 57 | 810 | 0.0704 | 0.0352 |
| birds.jpg | 1 | 3 | 57 | 830 | 0.0687 | 0.0229 |
| birds.jpg | 1 | 4 | 57 | 810 | 0.0704 | 0.0176 |
| birds.jpg | 64 | 2 | 82 | 1800 | 0.0456 | 0.0228 |
| birds.jpg | 64 | 3 | 82 | 1610 | 0.0509 | 0.0170 |
| birds.jpg | 64 | 4 | 82 | 1520 | 0.0539 | 0.0135 |
| fish.jpg | 0 | 2 | 829 | 1630 | 0.5086 | 0.2543 |
| fish.jpg | 0 | 3 | 829 | 1410 | 0.5879 | 0.1960 |
| fish.jpg | 0 | 4 | 829 | 1380 | 0.6007 | 0.1502 |
| fish.jpg | 1 | 2 | 867 | 1500 | 0.5780 | 0.2890 |
| fish.jpg | 1 | 3 | 867 | 1400 | 0.6193 | 0.2064 |
| fish.jpg | 1 | 4 | 867 | 1500 | 0.5780 | 0.1445 |
| fish.jpg | 64 | 2 | 3641 | 1800 | 2.0228 | 1.0114 |
| fish.jpg | 64 | 3 | 3641 | 1610 | 2.2615 | 0.7538 |
| fish.jpg | 64 | 4 | 3641 | 1520 | 2.3954 | 0.5988 |
| lion.jpg | 0 | 2 | 130 | 870 | 0.1494 | 0.0747 |
| lion.jpg | 0 | 3 | 130 | 880 | 0.1477 | 0.0492 |
| lion.jpg | 0 | 4 | 130 | 880 | 0.1477 | 0.0369 |
| lion.jpg | 1 | 2 | 140 | 910 | 0.1538 | 0.0769 |
| lion.jpg | 1 | 3 | 140 | 920 | 0.1522 | 0.0507 |
| lion.jpg | 1 | 4 | 140 | 910 | 0.1538 | 0.0385 |
| lion.jpg | 64 | 2 | 428 | 960 | 0.4458 | 0.2229 |
| lion.jpg | 64 | 3 | 428 | 960 | 0.4458 | 0.1486 |
| lion.jpg | 64 | 4 | 428 | 1070 | 0.4000 | 0.1000 |
| snake.jpg | 0 | 2 | 134 | 1030 | 0.1301 | 0.0650 |
| snake.jpg | 0 | 3 | 134 | 1110 | 0.1207 | 0.0402 |
| snake.jpg | 0 | 4 | 134 | 990 | 0.1354 | 0.0338 |
| snake.jpg | 1 | 2 | 139 | 940 | 0.1479 | 0.0739 |
| snake.jpg | 1 | 3 | 139 | 990 | 0.1404 | 0.0468 |
| snake.jpg | 1 | 4 | 139 | 970 | 0.1433 | 0.0358 |
| snake.jpg | 64 | 2 | 466 | 1050 | 0.4438 | 0.2219 |
| snake.jpg | 64 | 3 | 466 | 1070 | 0.4355 | 0.1452 |
| snake.jpg | 64 | 4 | 466 | 1070 | 0.4355 | 0.1089 |
| view.jpg | 0 | 2 | 237 | 1120 | 0.2116 | 0.1058 |
| view.jpg | 0 | 3 | 237 | 1060 | 0.2236 | 0.0745 |
| view.jpg | 0 | 4 | 237 | 1110 | 0.2135 | 0.0534 |
| view.jpg | 1 | 2 | 252 | 1110 | 0.2270 | 0.1135 |
| view.jpg | 1 | 3 | 252 | 1030 | 0.2447 | 0.0816 |
| view.jpg | 1 | 4 | 252 | 1040 | 0.2423 | 0.0606 |
| view.jpg | 64 | 2 | 916 | 1040 | 0.8808 | 0.4404 |
| view.jpg | 64 | 3 | 916 | 1040 | 0.8808 | 0.2936 |
| view.jpg | 64 | 4 | 916 | 1600 | 0.5725 | 0.1431 |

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

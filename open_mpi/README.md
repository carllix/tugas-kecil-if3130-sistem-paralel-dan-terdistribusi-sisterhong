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

| Image Name | mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time(user) (ms) |
| ---------- | ---- | --------------- | -------------------- | ---------------- | --------------------- |
| birds.jpg  | 0    | 4               | 6                    | 1                | 20                    |
| birds.jpg  | 1    | 2               | 5                    | 1                | 23                    |
| birds.jpg  | 64   | 2               | 31                   | 1                | 52                    |
| fish.jpg   | 0    | 108             | 591                  | 78               | 551                   |
| fish.jpg   | 1    | 128             | 623                  | 63               | 569                   |
| fish.jpg   | 64   | 114             | 3369                 | 95               | 2529                  |
| lion.jpg   | 0    | 8               | 61                   | 30               | 71                    |
| lion.jpg   | 1    | 8               | 64                   | 9                | 76                    |
| lion.jpg   | 64   | 88              | 362                  | 9                | 301                   |
| snake.jpg  | 0    | 10              | 62                   | 12               | 70                    |
| snake.jpg  | 1    | 10              | 65                   | 13               | 72                    |
| snake.jpg  | 64   | 10              | 395                  | 10               | 336                   |
| view.jpg   | 0    | 20              | 144                  | 23               | 152                   |
| view.jpg   | 1    | 23              | 146                  | 19               | 160                   |
| view.jpg   | 64   | 20              | 824                  | 23               | 616                   |

#### Parallel Version

| Image Name | mode | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time(user) (ms) |
| ---------- | ---- | ----------- | --------------- | -------------------- | ---------------- | --------------------- |
| birds.jpg  | 0    | 2           | 3               | 10                   | 1                | 120                   |
| birds.jpg  | 0    | 3           | 3               | 9                    | 1                | 110                   |
| birds.jpg  | 0    | 4           | 3               | 14                   | 1                | 120                   |
| birds.jpg  | 1    | 2           | 2               | 7                    | 1                | 90                    |
| birds.jpg  | 1    | 3           | 3               | 9                    | 1                | 90                    |
| birds.jpg  | 1    | 4           | 3               | 17                   | 1                | 90                    |
| birds.jpg  | 64   | 2           | 3               | 13                   | 0                | 90                    |
| birds.jpg  | 64   | 3           | 4               | 13                   | 0                | 120                   |
| birds.jpg  | 64   | 4           | 2               | 15                   | 2                | 50                    |
| fish.jpg   | 0    | 2           | 215             | 518                  | 99               | 570                   |
| fish.jpg   | 0    | 3           | 126             | 410                  | 81               | 380                   |
| fish.jpg   | 0    | 4           | 117             | 378                  | 84               | 340                   |
| fish.jpg   | 1    | 2           | 145             | 505                  | 79               | 510                   |
| fish.jpg   | 1    | 3           | 117             | 408                  | 68               | 360                   |
| fish.jpg   | 1    | 4           | 121             | 518                  | 71               | 340                   |
| fish.jpg   | 64   | 2           | 153             | 753                  | 103              | 670                   |
| fish.jpg   | 64   | 3           | 151             | 562                  | 86               | 440                   |
| fish.jpg   | 64   | 4           | 164             | 436                  | 87               | 430                   |
| lion.jpg   | 0    | 2           | 11              | 66                   | 10               | 140                   |
| lion.jpg   | 0    | 3           | 11              | 54                   | 8                | 120                   |
| lion.jpg   | 0    | 4           | 10              | 58                   | 10               | 110                   |
| lion.jpg   | 1    | 2           | 7               | 71                   | 8                | 190                   |
| lion.jpg   | 1    | 3           | 12              | 61                   | 9                | 120                   |
| lion.jpg   | 1    | 4           | 11              | 70                   | 8                | 110                   |
| lion.jpg   | 64   | 2           | 11              | 109                  | 8                | 150                   |
| lion.jpg   | 64   | 3           | 12              | 93                   | 12               | 140                   |
| lion.jpg   | 64   | 4           | 11              | 78                   | 9                | 120                   |
| snake.jpg  | 0    | 2           | 17              | 84                   | 14               | 190                   |
| snake.jpg  | 0    | 3           | 16              | 66                   | 10               | 150                   |
| snake.jpg  | 0    | 4           | 16              | 61                   | 13               | 120                   |
| snake.jpg  | 1    | 2           | 16              | 75                   | 12               | 150                   |
| snake.jpg  | 1    | 3           | 14              | 68                   | 10               | 140                   |
| snake.jpg  | 1    | 4           | 12              | 65                   | 12               | 130                   |
| snake.jpg  | 64   | 2           | 15              | 145                  | 19               | 210                   |
| snake.jpg  | 64   | 3           | 14              | 116                  | 14               | 190                   |
| snake.jpg  | 64   | 4           | 15              | 123                  | 12               | 180                   |
| view.jpg   | 0    | 2           | 28              | 175                  | 25               | 220                   |
| view.jpg   | 0    | 3           | 23              | 127                  | 23               | 190                   |
| view.jpg   | 0    | 4           | 35              | 188                  | 27               | 200                   |
| view.jpg   | 1    | 2           | 29              | 158                  | 28               | 220                   |
| view.jpg   | 1    | 3           | 20              | 132                  | 17               | 140                   |
| view.jpg   | 1    | 4           | 35              | 111                  | 18               | 160                   |
| view.jpg   | 64   | 2           | 20              | 208                  | 18               | 200                   |
| view.jpg   | 64   | 3           | 23              | 174                  | 19               | 220                   |
| view.jpg   | 64   | 4           | 28              | 291                  | 27               | 160                   |

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes

| Image     | mode |  p  | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup $\text{S}_p$ | Efficiency $\text{E}_p$ |
| :-------- | :--- | :-: | :---------------: | :-----------------: | :------------------: | :---------------------: |
| birds.jpg | 0    |  2  |        20         |         120         |        0.1667        |         0.0833          |
| birds.jpg | 0    |  3  |        20         |         110         |        0.1818        |         0.0606          |
| birds.jpg | 0    |  4  |        20         |         120         |        0.1667        |         0.0417          |
| birds.jpg | 1    |  2  |        23         |         90          |        0.2556        |         0.1278          |
| birds.jpg | 1    |  3  |        23         |         90          |        0.2556        |         0.0852          |
| birds.jpg | 1    |  4  |        23         |         90          |        0.2556        |         0.0639          |
| birds.jpg | 64   |  2  |        52         |         90          |        0.5778        |         0.2889          |
| birds.jpg | 64   |  3  |        52         |         120         |        0.4333        |         0.1444          |
| birds.jpg | 64   |  4  |        52         |         50          |        1.0400        |         0.2600          |
| fish.jpg  | 0    |  2  |        551        |         570         |        0.9667        |         0.4833          |
| fish.jpg  | 0    |  3  |        551        |         380         |        1.4500        |         0.4833          |
| fish.jpg  | 0    |  4  |        551        |         340         |        1.6206        |         0.4051          |
| fish.jpg  | 1    |  2  |        569        |         510         |        1.1157        |         0.5578          |
| fish.jpg  | 1    |  3  |        569        |         360         |        1.5806        |         0.5269          |
| fish.jpg  | 1    |  4  |        569        |         340         |        1.6735        |         0.4184          |
| fish.jpg  | 64   |  2  |       2529        |         670         |        3.7746        |         1.8873          |
| fish.jpg  | 64   |  3  |       2529        |         440         |        5.7477        |         1.9159          |
| fish.jpg  | 64   |  4  |       2529        |         430         |        5.8837        |         1.4709          |
| lion.jpg  | 0    |  2  |        71         |         140         |        0.5071        |         0.2536          |
| lion.jpg  | 0    |  3  |        71         |         120         |        0.5917        |         0.1972          |
| lion.jpg  | 0    |  4  |        71         |         110         |        0.6455        |         0.1614          |
| lion.jpg  | 1    |  2  |        76         |         190         |        0.4000        |         0.2000          |
| lion.jpg  | 1    |  3  |        76         |         120         |        0.6333        |         0.2111          |
| lion.jpg  | 1    |  4  |        76         |         110         |        0.6909        |         0.1727          |
| lion.jpg  | 64   |  2  |        301        |         150         |        2.0067        |         1.0033          |
| lion.jpg  | 64   |  3  |        301        |         140         |        2.1500        |         0.7167          |
| lion.jpg  | 64   |  4  |        301        |         120         |        2.5083        |         0.6271          |
| snake.jpg | 0    |  2  |        70         |         190         |        0.3684        |         0.1842          |
| snake.jpg | 0    |  3  |        70         |         150         |        0.4667        |         0.1556          |
| snake.jpg | 0    |  4  |        70         |         120         |        0.5833        |         0.1458          |
| snake.jpg | 1    |  2  |        72         |         150         |        0.4800        |         0.2400          |
| snake.jpg | 1    |  3  |        72         |         140         |        0.5143        |         0.1714          |
| snake.jpg | 1    |  4  |        72         |         130         |        0.5538        |         0.1385          |
| snake.jpg | 64   |  2  |        336        |         210         |        1.6000        |         0.8000          |
| snake.jpg | 64   |  3  |        336        |         190         |        1.7684        |         0.5895          |
| snake.jpg | 64   |  4  |        336        |         180         |        1.8667        |         0.4667          |
| view.jpg  | 0    |  2  |        152        |         220         |        0.6909        |         0.3455          |
| view.jpg  | 0    |  3  |        152        |         190         |        0.8000        |         0.2667          |
| view.jpg  | 0    |  4  |        152        |         200         |        0.7600        |         0.1900          |
| view.jpg  | 1    |  2  |        160        |         220         |        0.7273        |         0.3636          |
| view.jpg  | 1    |  3  |        160        |         140         |        1.1429        |         0.3810          |
| view.jpg  | 1    |  4  |        160        |         160         |        1.0000        |         0.2500          |
| view.jpg  | 64   |  2  |        616        |         200         |        3.0800        |         1.5400          |
| view.jpg  | 64   |  3  |        616        |         220         |        2.8000        |         0.9333          |
| view.jpg  | 64   |  4  |        616        |         160         |        3.8500        |         0.9625          |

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

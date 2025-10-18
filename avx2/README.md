# Parallelization Report — Sobel Edge Detection with AVX2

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
Provide a short description of the purpose of this assignment, the Sobel edge detection algorithm in the given code, and the goal of applying OpenMPI parallelization.



## 2. Theory: Parallelizable Operations
Explain which operations or functions in the program can be parallelized and why.  
Examples:
- Pixel-by-pixel convolution in the Sobel operator is independent and can be distributed across processes.  
- Gradient magnitude and thresholding can also be computed in parallel since each pixel is independent.  
- Image I/O is not parallelized as it does not benefit significantly from MPI.  


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Describe how the workload is divided among MPI processes (e.g., row-wise distribution, block distribution). Mention how many processes you tested.

### 3.2 Code Modifications
Document the changes you made to the code. Use **before vs after** snippets and provide explanations.

Example:

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
With this
``` cpp
// Parallel version with MPI (row distribution example)
int rowsPerProcess = in.h / world_size;
int startRow = rank * rowsPerProcess;
int endRow   = (rank == world_size - 1) ? in.h - 1 : (startRow + rowsPerProcess);

for (int y = startRow; y < endRow; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
You may also include screenshots of modified sections and highlight the differences.


## 4. Results and Evaluation

### 4.1 Correctness
Implementasi AVX2 menghasilkan citra yang identik dengan versi serial untuk semua mode operasi. Berikut dapat dilihat hasil citra versi serial dan paralel.

| Input Image                       | mode | Serial Output                           | Parallel Output                         |
| --------------------------------- | ---- | --------------------------------------- | --------------------------------------- |
| ![input](../test_cases/birds.jpg) | 0    | ![serial](./output-serial/birds-0.jpg)  | ![parallel](./output-avx2/birds-0.jpg)  |
| ![input](../test_cases/birds.jpg) | 1    | ![serial](./output-serial/birds-1.jpg)  | ![parallel](./output-avx2/birds-1.jpg)  |
| ![input](../test_cases/birds.jpg) | 64   | ![serial](./output-serial/birds-64.jpg) | ![parallel](./output-avx2/birds-64.jpg) |
| ![input](../test_cases/fish.jpg)  | 0    | ![serial](./output-serial/fish-0.jpg)   | ![parallel](./output-avx2/fish-0.jpg)   |
| ![input](../test_cases/fish.jpg)  | 1    | ![serial](./output-serial/fish-1.jpg)   | ![parallel](./output-avx2/fish-1.jpg)   |
| ![input](../test_cases/fish.jpg)  | 64   | ![serial](./output-serial/fish-64.jpg)  | ![parallel](./output-avx2/fish-64.jpg)  |
| ![input](../test_cases/lion.jpg)  | 0    | ![serial](./output-serial/lion-0.jpg)   | ![parallel](./output-avx2/lion-0.jpg)   |
| ![input](../test_cases/lion.jpg)  | 1    | ![serial](./output-serial/lion-1.jpg)   | ![parallel](./output-avx2/lion-1.jpg)   |
| ![input](../test_cases/lion.jpg)  | 64   | ![serial](./output-serial/lion-64.jpg)  | ![parallel](./output-avx2/lion-64.jpg)  |
| ![input](../test_cases/snake.jpg) | 0    | ![serial](./output-serial/snake-0.jpg)  | ![parallel](./output-avx2/snake-0.jpg)  |
| ![input](../test_cases/snake.jpg) | 1    | ![serial](./output-serial/snake-1.jpg)  | ![parallel](./output-avx2/snake-1.jpg)  |
| ![input](../test_cases/snake.jpg) | 64   | ![serial](./output-serial/snake-64.jpg) | ![parallel](./output-avx2/snake-64.jpg) |
| ![input](../test_cases/view.jpg)  | 0    | ![serial](./output-serial/view-0.jpg)   | ![parallel](./output-avx2/view-0.jpg)   |
| ![input](../test_cases/view.jpg)  | 1    | ![serial](./output-serial/view-1.jpg)   | ![parallel](./output-avx2/view-1.jpg)   |
| ![input](../test_cases/view.jpg)  | 64   | ![serial](./output-serial/view-64.jpg)  | ![parallel](./output-avx2/view-64.jpg)  |


### 4.2 Performance Comparison

#### Serial Version
| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ----------- | ---- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg   | 0    | 1.81            | 5.36                 | 2.09             | 9.26            |
| birds.jpg   | 1    | 2.09            | 5.77                 | 1.94             | 9.80            |
| birds.jpg   | 64   | 1.62            | 45.29                | 1.90             | 48.81           |
| fish.jpg    | 0    | 126.44          | 568.11               | 112.21           | 806.76          |
| fish.jpg    | 1    | 119.10          | 569.33               | 95.13            | 783.56          |
| fish.jpg    | 64   | 131.80          | 5393.17              | 111.97           | 5636.94         |
| lion.jpg    | 0    | 11.54           | 64.69                | 14.69            | 90.92           |
| lion.jpg    | 1    | 9.99            | 61.13                | 12.68            | 83.80           |
| lion.jpg    | 64   | 9.40            | 579.95               | 12.44            | 601.79          |
| snake.jpg   | 0    | 12.38           | 57.69                | 18.91            | 88.98           |
| snake.jpg   | 1    | 12.55           | 63.23                | 18.72            | 94.50           |
| snake.jpg   | 64   | 12.80           | 679.11               | 14.88            | 706.79          |
| view.jpg    | 0    | 24.75           | 130.35               | 26.80            | 181.90          |
| view.jpg    | 1    | 24.77           | 139.78               | 24.27            | 188.82          |
| view.jpg    | 64   | 24.59           | 1279.72              | 29.25            | 1333.56         |

#### Parallel Version
| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ----------- | ---- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg   | 0    | 1.73            | 4.58                 | 2.13             | 8.44            |
| birds.jpg   | 1    | 2.09            | 6.70                 | 1.98             | 10.77           |
| birds.jpg   | 64   | 1.97            | 10.19                | 2.12             | 14.28           |
| fish.jpg    | 0    | 127.98          | 518.86               | 106.74           | 753.58          |
| fish.jpg    | 1    | 121.68          | 546.70               | 91.96            | 760.34          |
| fish.jpg    | 64   | 121.04          | 862.85               | 109.76           | 1,093.65        |
| lion.jpg    | 0    | 10.81           | 54.71                | 14.05            | 79.57           |
| lion.jpg    | 1    | 10.46           | 58.23                | 14.92            | 83.61           |
| lion.jpg    | 64   | 9.38            | 98.03                | 11.95            | 119.36          |
| snake.jpg   | 0    | 11.59           | 51.67                | 14.60            | 77.86           |
| snake.jpg   | 1    | 12.17           | 56.21                | 15.02            | 83.40           |
| snake.jpg   | 64   | 11.98           | 168.58               | 14.46            | 195.02          |
| view.jpg    | 0    | 24.97           | 121.98               | 29.74            | 176.69          |
| view.jpg    | 1    | 24.13           | 135.27               | 26.70            | 186.10          |
| view.jpg    | 64   | 25.43           | 236.45               | 28.68            | 290.56          |

### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / 8

| Image Name | Mode | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup (Sₚ) | Efficiency (Eₚ) |
| ---------- | ---- | ----------------- | ------------------- | ------------ | --------------- |
| birds.jpg  | 0    | 5.36              | 4.58                | 1.17         | 0.15            |
| birds.jpg  | 1    | 5.77              | 6.70                | 0.86         | 0.11            |
| birds.jpg  | 64   | 45.29             | 10.19               | 4.44         | 0.56            |
| fish.jpg   | 0    | 568.11            | 518.86              | 1.09         | 0.14            |
| fish.jpg   | 1    | 569.33            | 546.70              | 1.04         | 0.13            |
| fish.jpg   | 64   | 5393.17           | 862.85              | 6.25         | 0.78            |
| lion.jpg   | 0    | 64.69             | 54.71               | 1.18         | 0.15            |
| lion.jpg   | 1    | 61.13             | 58.23               | 1.05         | 0.13            |
| lion.jpg   | 64   | 579.95            | 98.03               | 5.92         | 0.74            |
| snake.jpg  | 0    | 57.69             | 51.67               | 1.12         | 0.14            |
| snake.jpg  | 1    | 63.23             | 56.21               | 1.12         | 0.14            |
| snake.jpg  | 64   | 679.11            | 168.58              | 4.03         | 0.50            |
| view.jpg   | 0    | 130.35            | 121.98              | 1.07         | 0.13            |
| view.jpg   | 1    | 139.78            | 135.27              | 1.03         | 0.13            |
| view.jpg   | 64   | 1279.72           | 236.45              | 5.41         | 0.68            |


## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. Additional Notes (Optional)
- Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).  
- Observations for different input sizes (small vs large images).  
- Any optimizations beyond the basic parallelization.  



## 8. References
List any references you used (books, lecture notes, research papers, or online sources).



## 9. How to Run
How to run the programs (compiling and running process must atleast)
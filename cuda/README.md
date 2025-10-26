# Parallelization Report — Sobel Edge Detection with CUDA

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
7. [References](#7-references)
8. [How to Run](#8-how-to-run)

## 1. Introduction

Tugas kecil ini bertujuan untuk menerapkan CUDA (Compute Unified Device Architecture) dalam proses paralelisasi algoritma Sobel Edge Detection yang sebelumnya diimplementasikan secara serial. Algoritma Sobel digunakan untuk mendeteksi tepi pada citra dengan menghitung gradien intensitas piksel menggunakan dua kernel konvolusi 3×3 (horizontal dan vertikal).Nilai gradien yang diperoleh dapat ditampilkan dalam tiga mode:

1. **Mode 0 (Gradient Magnitude)**: menampilkan kekuatan gradien secara langsung dalam skala abu-abu (0-255).
2. **Mode 1 (Binary Threshold – Inverted)**: menghasilkan citra biner berdasarkan nilai threshold 128, dimana piksel dengan gradien di atas threshold akan berwarna hitam (0), sedangkan yang di bawah atau sama dengan threshold akan berwarna putih (255).
3. **Mode n (Multi-Level Threshold)**: membagi citra menjadi beberapa level intensitas berdasarkan sejumlah threshold yang ditentukan, menghasilkan efek posterisasi atau quantization pada gambar.

## 2. Theory: Parallelizable Operations

CUDA memungkinkan thread-level parallelism, di mana ribuan thread dapat dijalankan secara bersamaan pada GPU. Dalam algoritma Sobel, hampir seluruh tahap komputasi dapat diparalelkan karena setiap piksel dapat diproses secara independen.
Operasi yang dapat diparalelkan meliputi:

- Konvolusi piksel-per-piksel dengan kernel Sobel horizontal dan vertikal, karena setiap thread dapat menangani satu piksel input secara mandiri.
- Perhitungan magnitudo gradien (gradient magnitude) dan thresholding, yang juga bersifat independen untuk setiap piksel.
- Penulisan hasil (output) ke citra keluaran dapat dilakukan secara paralel oleh thread sesuai posisi pikselnya.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Pada versi CUDA, proses paralelisasi dilakukan menggunakan GPU thread parallelism, di mana setiap thread bertanggung jawab untuk memproses satu piksel pada citra.

Workload dibagi berdasarkan koordinat (x, y) dari setiap piksel, dengan pembagian otomatis oleh grid dan block:
- Setiap thread block menangani sekelompok piksel bersebelahan.
- Ukuran block yang umum digunakan adalah dim3 block(16, 16) untuk menjaga efisiensi akses memori.
- Jumlah block ditentukan berdasarkan dimensi citra
### 3.2 Code Modifications

Berikut perubahan yang dilakukan terhadap kode program serial:

#### Perubahan 1: Alokasi memori pada device transfer dari host ke device dan dealokasi memori
```cpp
unsigned char *d_in, *d_out;
int *d_thresholds;
cudaMalloc(&d_in,  imgSize);
cudaMalloc(&d_out, imgSize);
if (!thresholds.empty())
    cudaMalloc(&d_thresholds, thresholds.size() * sizeof(int));

```
```cpp
cudaFree(d_in);
cudaFree(d_out);
if (!thresholds.empty()) cudaFree(d_thresholds);
```
**Penjelasan:**  
- cudaMalloc() berfungsi seperti malloc() pada C, tetapi untuk GPU memory, alokasi ini dilakukan sebelum data dikirim dari host ke device.
- cudaFree() digunakan untuk menghapus alokasi memori di GPU, pembebasan dilakukan setelah seluruh data selesai digunakan.

#### Perubahan 2: Alokasi memori pada device transfer dari host ke device dan dari device ke host
```cpp
cudaMemcpy(d_in, img.p.data(), imgSize, cudaMemcpyHostToDevice);
if (!thresholds.empty())
    cudaMemcpy(d_thresholds, thresholds.data(), thresholds.size() * sizeof(int), cudaMemcpyHostToDevice);
```
```cpp
cudaMemcpy(res.p.data(), d_out, imgSize, cudaMemcpyDeviceToHost);
```
- cudaMemcpyHostToDevice menunjukkan arah transfer dari CPU → GPU, ini dilakukan sebelum kernel Sobel dijalankan, agar semua data tersedia di device.


#### Perubahan 3 : Atribut fungsi sobel
**Sebelum:**
```cpp
Image sobel(const Image &in, int mode, const std::vector<int>& thresholds) 
```

**Sesudah:**
```cpp
__global__ void sobel(const unsigned char *in, unsigned char *out,int w, int h,int mode,int *thresholds,int numThresholds) 
```
**Penjelasan:**  
Fungsi sekarang diberi atribut __global__ agar bisa dijalankan di GPU.


#### Perubahan 4 : Loop 2D (x, y) diganti perhitungan posisi thread (blockIdx, threadIdx)
**Sebelum:**
```cpp
for(int y=1;y<in.h-1;y++){
    for(int x=1;x<in.w-1;x++)
```
**Sesudah:**
```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;

if (x >= w || y >= h) return;        
// edge pixels
if (x==0 || y==0 || x==w-1 || y==h-1){
    out[y*w + x] = in[y*w + x];      
    return;
}
```
**Penjelasan:**  
blockIdx, threadIdx, blockDim adalah variabel built-in CUDA yang menentukan posisi thread dalam grid 2D.
#### Perubahan 5 : Setiap thread GPU memproses satu piksel
**Sebelum:**
```cpp
for(int x=1;x<in.w-1;x++){
    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++)
        for(int kx=-1; kx<=1; kx++){
            int px=in.at(x+kx,y+ky);
            sx += px * Gx[ky+1][kx+1];
            sy += px * Gy[ky+1][kx+1];
        }
```
**Sesudah:**
```cpp
for (int ky=-1; ky<=1; ky++) {
    for (int kx=-1; kx<=1; kx++) {
        int px = in[(y+ky)*w + (x+kx)];
        sx += px * Gx[ky+1][kx+1];
        sy += px * Gy[ky+1][kx+1];
    }
}
```
**Penjelasan:**  
Setiap thread menghitung gradien untuk 1 piksel berdasarkan 3×3 tetangganya


## 4. Results and Evaluation

### 4.1 Correctness

Implementasi CUDA menghasilkan citra yang identik dengan versi serial untuk semua mode operasi.


| Input Image                       | mode | Serial Output                           | Parallel Output                         |
| --------------------------------- | ---- | --------------------------------------- | --------------------------------------- |
| ![input](../test_cases/birds.jpg) | 0    | ![serial](./output-serial/birds-0.jpg)  | ![parallel](./output-cuda/birds-0.jpg)  |
| ![input](../test_cases/birds.jpg) | 1    | ![serial](./output-serial/birds-1.jpg)  | ![parallel](./output-cuda/birds-1.jpg)  |
| ![input](../test_cases/birds.jpg) | 64   | ![serial](./output-serial/birds-64.jpg) | ![parallel](./output-cuda/birds-64.jpg) |
| ![input](../test_cases/fish.jpg)  | 0    | ![serial](./output-serial/fish-0.jpg)   | ![parallel](./output-cuda/fish-0.jpg)   |
| ![input](../test_cases/fish.jpg)  | 1    | ![serial](./output-serial/fish-1.jpg)   | ![parallel](./output-cuda/fish-1.jpg)   |
| ![input](../test_cases/fish.jpg)  | 64   | ![serial](./output-serial/fish-64.jpg)  | ![parallel](./output-cuda/fish-64.jpg)  |
| ![input](../test_cases/lion.jpg)  | 0    | ![serial](./output-serial/lion-0.jpg)   | ![parallel](./output-cuda/lion-0.jpg)   |
| ![input](../test_cases/lion.jpg)  | 1    | ![serial](./output-serial/lion-1.jpg)   | ![parallel](./output-cuda/lion-1.jpg)   |
| ![input](../test_cases/lion.jpg)  | 64   | ![serial](./output-serial/lion-64.jpg)  | ![parallel](./output-cuda/lion-64.jpg)  |
| ![input](../test_cases/snake.jpg) | 0    | ![serial](./output-serial/snake-0.jpg)  | ![parallel](./output-cuda/snake-0.jpg)  |
| ![input](../test_cases/snake.jpg) | 1    | ![serial](./output-serial/snake-1.jpg)  | ![parallel](./output-cuda/snake-1.jpg)  |
| ![input](../test_cases/snake.jpg) | 64   | ![serial](./output-serial/snake-64.jpg) | ![parallel](./output-cuda/snake-64.jpg) |
| ![input](../test_cases/view.jpg)  | 0    | ![serial](./output-serial/view-0.jpg)   | ![parallel](./output-cuda/view-0.jpg)   |
| ![input](../test_cases/view.jpg)  | 1    | ![serial](./output-serial/view-1.jpg)   | ![parallel](./output-cuda/view-1.jpg)   |
| ![input](../test_cases/view.jpg)  | 64   | ![serial](./output-serial/view-64.jpg)  | ![parallel](./output-cuda/view-64.jpg)  |


### 4.2 Performance Comparison

#### Serial Version

| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | --------------- | -------------------- | ---------------- | --------------- |
| birds      | 0    | 5.44            | 1.47                 | 1.51             | 8.42            |
| birds      | 1    | 4.64            | 1.17                 | 0.97             | 6.78            |
| birds      | 64   | 4.47            | 13.29                | 0.97             | 18.73           |
| fish       | 0    | 175.33          | 130.64               | 71.26            | 377.23          |
| fish       | 1    | 143.66          | 122.69               | 42.67            | 309.02          |
| fish       | 64   | 136.79          | 1464.29              | 76.80            | 1677.88         |
| lion       | 0    | 8.25            | 12.80                | 8.12             | 29.17           |
| lion       | 1    | 8.28            | 12.92                | 7.79             | 28.99           |
| lion       | 64   | 7.80            | 158.91               | 9.10             | 175.81          |
| snake      | 0    | 13.17           | 13.50                | 11.70            | 38.37           |
| snake      | 1    | 11.14           | 13.48                | 11.07            | 35.69           |
| snake      | 64   | 10.80           | 158.28               | 10.60            | 179.68          |
| view       | 0    | 19.01           | 29.85                | 21.21            | 70.07           |
| view       | 1    | 20.02           | 29.89                | 18.96            | 68.87           |
| view       | 64   | 19.63           | 364.37               | 20.66            | 404.66          |

#### Parallel Version

| Image Name | Mode | Input Time (ms) | Init Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | --------------- | -------------- | -------------------- | ---------------- | --------------- |
| birds      | 0    | 10.31           | 464.34         | 0.05                 | 1.65             | 476.35          |
| birds      | 1    | 7.80            | 464.97         | 0.13                 | 1.61             | 474.51          |
| birds      | 64   | 5.24            | 415.18         | 0.13                 | 1.51             | 422.06          |
| fish       | 0    | 187.96          | 444.85         | 0.40                 | 151.95           | 785.16          |
| fish       | 1    | 203.19          | 472.07         | 0.34                 | 117.95           | 793.55          |
| fish       | 64   | 189.66          | 432.78         | 0.62                 | 132.30           | 755.36          |
| lion       | 0    | 13.32           | 424.77         | 0.09                 | 18.94            | 457.12          |
| lion       | 1    | 11.72           | 384.49         | 0.14                 | 12.48            | 408.83          |
| lion       | 64   | 16.26           | 383.40         | 0.11                 | 13.90            | 413.67          |
| snake      | 0    | 17.02           | 434.97         | 0.07                 | 20.50            | 472.56          |
| snake      | 1    | 17.16           | 493.78         | 0.05                 | 17.77            | 528.76          |
| snake      | 64   | 19.88           | 398.96         | 0.20                 | 20.11            | 439.15          |
| view       | 0    | 34.67           | 443.54         | 0.17                 | 39.00            | 517.38          |
| view       | 1    | 28.77           | 405.36         | 0.09                 | 38.14            | 472.36          |
| view       | 64   | 32.63           | 403.30         | 0.20                 | 42.43            | 478.56          |




### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Processes

| Image Name | Mode | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup |
| ---------- | ---- | ----------------- | ------------------- | ------- |
| birds      | 0    | 1.47              | 0.05                | 29.40   |
| birds      | 1    | 1.17              | 0.13                | 9.00    |
| birds      | 64   | 13.29             | 0.13                | 102.23  |
| fish       | 0    | 130.64            | 0.40                | 326.60  |
| fish       | 1    | 122.69            | 0.34                | 360.26  |
| fish       | 64   | 1464.29           | 0.62                | 2362.40 |
| lion       | 0    | 12.80             | 0.09                | 142.22  |
| lion       | 1    | 12.92             | 0.14                | 92.29   |
| lion       | 64   | 158.91            | 0.11                | 1444.64 |
| snake      | 0    | 13.50             | 0.07                | 192.86  |
| snake      | 1    | 13.48             | 0.05                | 269.60  |
| snake      | 64   | 158.28            | 0.20                | 791.40  |
| view       | 0    | 29.85             | 0.17                | 175.59  |
| view       | 1    | 29.89             | 0.09                | 332.11  |
| view       | 64   | 364.37            | 0.20                | 1821.85 |



## 5. Discussion
Berdasarkan hasil pengujian, CUDA memberikan peningkatan kecepatan pada process time yang sangat signifikan dibandingkan serial dengan versi serial

Speed up paling signifikan terdapat pada setitiap gambar dalam mode 64, speed up sebanyak 102.33x di gambar birds hingga 2362x pada gambar fish. Hal ini karena mode 64 memiliki beban komputasi yang paling besar dibanding mode lain nya. 

yang cukup menarik adalah proccessing time tiap gambar cenderung memiliki waktu yang sama meskipun ukuran tiap gambar berbeda beda dan berbeda mode pula. Akibatnya, speedup bervariasi antar gambar karena versi serial membutuhkan waktu yang meningkat seiring kompleksitas, sedangkan versi CUDA tetap relatif konstan.

Namun CUDA memiliki overhead waktu yang besar pada saat tahap inisialisasi, yaitu saat transfer data/alokasi memori dari host ke device.

## 6. Conclusion
CUDA terbukti meningkatkan kecepatan processing algoritma sobel dengan speedup yang tinggi, dengan bukti processing time tiap gambar memiliki waktu yang sangat kecil dan kisaran waktu yang tidak jauh berbeda yaitu <0.5 ms meskipun untuk gambar yang memiliki ukuran berbeda, hal ini karena pembagian kerja algoritma yang dibagi ke banyak thread GPU.

Namun CUDA memiliki overhead yang cukup besar saat proses inisiasi sehingga memperlambat total time.

Secara keseluruhan, dapat disimpulkan bahwa CUDA sangat efektif untuk mempercepat algoritma berbasis piksel seperti Sobel Edge Detection, dan semakin besar ukuran gambar, semakin signifikan peningkatan performa yang diperoleh.

## 7. References
- [Slides kuliah](https://edunex.itb.ac.id/courses/78296/preview/365823)
- https://cuda-tutorial.readthedocs.io/en/latest/tutorials/
- [Spesifikasi Tucil Sistem Paralel dan Terdistribusi 2025](https://docs.google.com/document/d/1tru-C48iswEWh8qn6rUzmhIsyPROxsuieCCyZ0RTtkY/edit?usp=sharing)

## 8. How to Run

### Compile

```bash
nvcc cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
```

### Run Single Test

```bash
./cuda n input.jpg output.jpg  > output.txt
```

**Example:**

```bash
# Mode 0 (Gradient Magnitude)
./cuda 0 ../test_cases/birds.jpg output.jpg > output.txt
```

### Run All Tests

```bash
chmod +x test.sh
./test.sh
```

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
7. [References](#7-references)  
8. [How to Run](#8-how-to-run)  



## 1. Introduction
Tugas kecil ini bertujuan untuk menerapkan AVX2 (Advanced Vector Extensions 2) dalam proses paralelisasi algoritma Sobel Edge Detection yang sebelumnya diimplementasikan secara serial. Algoritma Sobel digunakan untuk mendeteksi tepi pada citra dengan menghitung gradien intensitas piksel menggunakan dua kernel konvolusi 3×3 (horizontal dan vertikal). Nilai gradien yang diperoleh dapat ditampilkan dalam tiga mode:

1. **Mode 0 (Gradient Magnitude)**: menampilkan kekuatan gradien secara langsung dalam skala abu-abu (0-255).
2. **Mode 1 (Binary Threshold – Inverted)**: menghasilkan citra biner berdasarkan nilai threshold 128, dimana piksel dengan gradien di atas threshold akan berwarna hitam (0), sedangkan yang di bawah atau sama dengan threshold akan berwarna putih (255).
3. **Mode n (Multi-Level Threshold)**: membagi citra menjadi beberapa level intensitas berdasarkan sejumlah threshold yang ditentukan, menghasilkan efek posterisasi atau quantization pada gambar.

Tujuan utama dari penggunaan AVX2 adalah untuk mempercepat proses komputasi Sobel dengan memanfaatkan instruksi SIMD (Single Instruction, Multiple Data). Pendekatan ini memungkinkan pemrosesan 8 piksel secara simultan dalam satu instruksi, berbeda dengan OpenMP yang menggunakan multi-threading pada arsitektur shared memory atau Open MPI yang menggunakan multi-processing pada arsitektur distributed memory.

## 2. Theory: Parallelizable Operations
AVX2 merupakan set instruksi SIMD yang memungkinkan operasi data-level parallelism, dimana satu instruksi dapat dieksekusi pada multiple data secara bersamaan. Beberapa operasi dalam algoritma Sobel yang dapat diparalelkan dengan AVX2 antara lain:

**Konvolusi Sobel (Gx dan Gy)**  
Perhitungan konvolusi kernel 3×3 dapat diparalelkan karena setiap piksel output hanya bergantung pada neighborhood 3×3 di sekitarnya. Dengan AVX2, kita dapat memproses 8 piksel sekaligus dalam satu iterasi loop menggunakan register 256-bit. Operasi perkalian dan penjumlahan untuk 8 piksel dilakukan secara paralel menggunakan intrinsic functions seperti `_mm256_mullo_epi32()` dan `_mm256_add_epi32()`.

**Perhitungan Gradient Magnitude**  
Perhitungan magnitude gradien G = √(sx² + sy²) juga diparalelkan untuk 8 piksel sekaligus. Operasi kuadrat (sx², sy²), penjumlahan, dan akar kuadrat dilakukan menggunakan instruksi AVX2. Meskipun operasi sqrt memerlukan konversi tipe data dari integer ke float, overhead ini masih lebih kecil dibandingkan dengan gain dari paralelisasi setelah dilakukan percobaann.

**Thresholding (Mode 0 dan 1)**  
Untuk Mode 0, dilakukan pemrosesan paralel berupa operasi clamping nilai gradien ke range 0-255 menggunakan `_mm256_min_epi32()`. Sementara itu untuk Mode 1, dilakukan pemrosesan paralel binary thresholding menggunakan operasi compare (`_mm256_cmpgt_epi32()`) dan masking (`_mm256_andnot_si256()`). Semua eksekusi tersebut dilakukan paralel untuk 8 piksel.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy

Pendekatan yang digunakan adalah **data-level parallelism dengan SIMD vectorization**. Strategi ini memanfaatkan instruksi AVX2 untuk memproses 8 piksel secara simultan dalam register 256-bit. Berbeda dengan thread-level parallelism (OpenMP) atau process-level parallelism (MPI), SIMD bekerja pada level instruksi processor yang lebih rendah sehingga overhead-nya minimal.

Loop horizontal (x-axis) dimodifikasi untuk memproses 8 piksel per iterasi dengan increment `x += 8` selama masih ada 8 piksel tersisa. Setiap iterasi menggunakan register 256-bit (`__m256i` untuk integer 32-bit, `__m256` untuk float) untuk menyimpan 8 nilai sekaligus. Operasi konvolusi kernel 3×3, perhitungan gradient magnitude, dan thresholding (untuk Mode 0 dan 1) dilakukan secara paralel menggunakan intrinsic functions AVX2 seperti `_mm256_mullo_epi32()`, `_mm256_add_epi32()`, dan `_mm256_sqrt_ps()`.

Untuk memastikan semua piksel terproses dengan benar, implementasi menggunakan scalar fallback dimana piksel sisa yang kurang dari 8 di akhir setiap baris diproses menggunakan kode serial biasa. Pada bagian thresholding Mode 0 dan Mode 1 diparalelkan sepenuhnya menggunakan operasi compare dan masking SIMD, sedangkan Mode n (multi-level threshold) tetap diimplementasikan secara serial setelah ekstraksi hasil dari register SIMD. Hal ini dikarenakan kompleksitas untuk memaralelkan multi-level thresholding cukup rumit. 

### 3.2 Code Modifications
Berikut perubahan yang dilakukan terhadap kode program serial:

#### Perubahan 1: Header dan Pre-compute

**Sebelum:**
```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <iomanip>

Image sobel(const Image &in, int mode, const std::vector &thresholds) {
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};
    Image out = in;
    
    for(int y=1; y<in.h-1; y++){
        for(int x=1; x<in.w-1; x++){
            // Proses 1 piksel per iterasi
```

**Sesudah:**
```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <iomanip>
#include <immintrin.h> // Header untuk AVX2 intrinsics

Image sobel(const Image &in, int mode, const std::vector &thresholds) {
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};
    Image out = in;
    
    // Pre-compute levels untuk mode multi-threshold
    std::vector levels;
    if (mode == 2) {
        int bins = thresholds.size() + 1;
        levels.resize(bins);
        for (int i = 0; i < bins; i++) {
            levels[i] = (255 * i) / (bins - 1);
        }
    }
    
    for(int y=1; y<in.h-1; y++){
        int x = 1;
        
        // Process 8 piksel sekaligus (SIMD)
        for(; x <= in.w-1-8; x+=8){
```

**Penjelasan:**  
Menambahkan header `<immintrin.h>` untuk mengakses intrinsic functions AVX2. Pre-compute dilakukan untuk menghindari perhitungan levels yang berulang pada setiap piksel di Mode n.

#### Perubahan 2: SIMD Vectorization pada Konvolusi

**Sebelum:**
```cpp
for(int y=1; y<in.h-1; y++){
    for(int x=1; x<in.w-1; x++){
        int sx=0, sy=0;
        for(int ky=-1; ky<=1; ky++)
            for(int kx=-1; kx<=1; kx++){
                int px=in.at(x+kx,y+ky);
                sx += px * Gx[ky+1][kx+1];
                sy += px * Gy[ky+1][kx+1];
            }
        int g = std::sqrt(sx*sx + sy*sy);
        // Apply thresholding...
    }
}
```

**Sesudah:**
```cpp
for(; x <= in.w-1-8; x+=8){
    // Inisialisasi akumulator untuk 8 piksel
    __m256i gx_vec = _mm256_setzero_si256();
    __m256i gy_vec = _mm256_setzero_si256();
    
    // Konvolusi 3x3 untuk 8 piksel sekaligus
    for(int ky=-1; ky<=1; ky++){
        for(int kx=-1; kx<=1; kx++){
            // Load 8 piksel dari gambar input
            __m128i pixels_128 = _mm_loadu_si128(
                reinterpret_cast(&in.p[(y+ky)*in.w + (x+kx)])
            );
            
            // Convert 8 piksel (8-bit) ke 8 integer (32-bit)
            __m256i pixels = _mm256_cvtepu8_epi32(pixels_128);
            
            int gx_coef = Gx[ky+1][kx+1];
            int gy_coef = Gy[ky+1][kx+1];
            
            // Kalikan 8 piksel dengan koefisien kernel (paralel)
            __m256i gx_mul = _mm256_mullo_epi32(pixels, _mm256_set1_epi32(gx_coef));
            __m256i gy_mul = _mm256_mullo_epi32(pixels, _mm256_set1_epi32(gy_coef));
            
            // Akumulasi hasil perkalian
            gx_vec = _mm256_add_epi32(gx_vec, gx_mul);
            gy_vec = _mm256_add_epi32(gy_vec, gy_mul);
        }
    }
```

**Penjelasan:**  
Loop x diubah menjadi increment by 8 (`x+=8`) dan menggunakan register 256-bit untuk menyimpan gradien 8 piksel. Operasi load, konversi, multiply, dan add semua dilakukan secara paralel untuk 8 piksel menggunakan intrinsic functions AVX2.

#### Perubahan 3: Paralelisasi Gradient Magnitude

**Sebelum:**
```cpp
int g = std::sqrt(sx*sx + sy*sy);
```

**Sesudah:**
```cpp
// Hitung sx² dan sy² untuk 8 piksel sekaligus
__m256i gx_sq = _mm256_mullo_epi32(gx_vec, gx_vec);
__m256i gy_sq = _mm256_mullo_epi32(gy_vec, gy_vec);
__m256i sum_sq = _mm256_add_epi32(gx_sq, gy_sq);

// Konversi ke float untuk operasi sqrt
__m256 sum_float = _mm256_cvtepi32_ps(sum_sq);
__m256 g_float = _mm256_sqrt_ps(sum_float);
__m256i g_vec = _mm256_cvttps_epi32(g_float);
```

**Penjelasan:**  
Operasi kuadrat, penjumlahan, dan akar kuadrat dilakukan secara paralel untuk 8 nilai gradien. Konversi ke float diperlukan karena AVX2 hanya menyediakan sqrt untuk tipe float (`_mm256_sqrt_ps`).

#### Perubahan 4: Paralelisasi Thresholding (Mode 0 & 1)

**Sebelum:**
```cpp
if(mode == 0) { 
    out.at(x,y) = (g > 255) ? 255 : g;
}
else if(mode == 1) { 
    out.at(x,y) = (g > thresholds[0]) ? 0 : 255;
}
```

**Sesudah:**
```cpp
if (mode == 0) {
    // Mode 0: Clamp ke 255 untuk 8 piksel sekaligus
    __m256i max_255 = _mm256_set1_epi32(255);
    __m256i output_vec = _mm256_min_epi32(g_vec, max_255);
    
    int output_arr[8];
    _mm256_storeu_si256(reinterpret_cast(output_arr), output_vec);
    for (int i = 0; i < 8; i++) {
        out.at(x + i, y) = (unsigned char)output_arr[i];
    }
}
else if (mode == 1) {
    // Mode 1: Binary threshold untuk 8 piksel sekaligus
    __m256i threshold_vec = _mm256_set1_epi32(thresholds[0]);
    __m256i mask = _mm256_cmpgt_epi32(g_vec, threshold_vec);
    
    __m256i val_255 = _mm256_set1_epi32(255);
    __m256i output_vec = _mm256_andnot_si256(mask, val_255);
    
    int output_arr[8];
    _mm256_storeu_si256(reinterpret_cast(output_arr), output_vec);
    for (int i = 0; i < 8; i++) {
        out.at(x + i, y) = (unsigned char)output_arr[i];
    }
}
```

**Penjelasan:**  
Mode 0 menggunakan operasi min untuk clamping 8 nilai sekaligus. Mode 1 menggunakan operasi compare dan bitwise untuk binary thresholding 8 piksel secara paralel. Hasilnya disimpan ke array lalu ditulis ke output image.

#### Perubahan 5: Scalar Fallback

**Sebelum:**
```cpp
// Tidak ada scalar fallback karena semua piksel diproses sama
```

**Sesudah:**
```cpp
// Process sisa piksel dengan serial biasa
for(; x<in.w-1; x++){
    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++)
        for(int kx=-1; kx<=1; kx++){
            int px=in.at(x+kx,y+ky);
            sx += px * Gx[ky+1][kx+1];
            sy += px * Gy[ky+1][kx+1];
        }
    int g = std::sqrt(sx*sx + sy*sy);
    
    // Apply thresholding sesuai mode...
}
```

**Penjelasan:**  
Piksel sisa yang kurang dari 8 di akhir setiap baris dieksekusi secara serial untuk memastikan semua piksel terproses dengan benar tanpa out-of-bounds access.



## 4. Results and Evaluation

### 4.1 Correctness
Implementasi AVX2 menghasilkan citra yang identik dengan versi serial untuk semua mode operasi. Berikut dapat dilihat hasil citra versi serial dan paralel. Selain itu, terdapat juga compare.txt pada folder ini yang merupakan hasil komparasi antara gambar serial dan paralel yang dihasilkan.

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
|-------------|------|-----------------|----------------------|------------------|-----------------|
| birds       | 0    | 1.75            | 5.60                 | 2.34             | 9.69            |
| birds       | 1    | 1.70            | 5.73                 | 2.37             | 9.80            |
| birds       | 64   | 2.06            | 45.14                | 1.87             | 49.07           |
| fish        | 0    | 127.37          | 548.74               | 118.76           | 794.87          |
| fish        | 1    | 130.16          | 568.97               | 91.38            | 790.51          |
| fish        | 64   | 118.41          | 5418.46              | 114.06           | 5650.93         |
| lion        | 0    | 10.73           | 62.07                | 14.54            | 87.34           |
| lion        | 1    | 10.05           | 58.78                | 13.09            | 81.92           |
| lion        | 64   | 11.23           | 472.40               | 16.62            | 500.25          |
| snake       | 0    | 15.14           | 77.58                | 16.40            | 109.12          |
| snake       | 1    | 13.49           | 63.34                | 15.23            | 92.06           |
| snake       | 64   | 11.94           | 658.07               | 15.46            | 685.47          |
| view        | 0    | 27.14           | 136.22               | 30.63            | 193.99          |
| view        | 1    | 25.81           | 144.03               | 30.55            | 200.39          |
| view        | 64   | 24.03           | 1289.69              | 28.93            | 1342.65         |

#### Parallel Version
| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|-------------|------|-----------------|----------------------|------------------|-----------------|
| birds       | 0    | 1.82            | 1.84                 | 2.35             | 6.01            |
| birds       | 1    | 1.89            | 1.73                 | 2.09             | 5.71            |
| birds       | 64   | 2.36            | 8.31                 | 3.60             | 14.27           |
| fish        | 0    | 130.67          | 151.95               | 120.10           | 402.72          |
| fish        | 1    | 117.85          | 147.39               | 87.61            | 352.85          |
| fish        | 64   | 120.81          | 483.23               | 114.22           | 718.26          |
| lion        | 0    | 16.07           | 17.26                | 15.45            | 48.78           |
| lion        | 1    | 10.35           | 15.65                | 14.02            | 40.02           |
| lion        | 64   | 17.42           | 65.20                | 13.53            | 96.15           |
| snake       | 0    | 17.72           | 14.89                | 14.49            | 47.10           |
| snake       | 1    | 12.60           | 17.66                | 16.54            | 46.80           |
| snake       | 64   | 13.69           | 130.91               | 16.14            | 160.74          |
| view        | 0    | 29.18           | 34.85                | 31.51            | 95.54           |
| view        | 1    | 26.44           | 38.05                | 29.06            | 93.55           |
| view        | 64   | 25.04           | 135.19               | 34.42            | 194.65          |

### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / p

Dimana p = 8, karena AVX2 memproses 8 elemen data secara paralel dalam satu instruksi

| Image Name | Mode | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup (Sₚ) | Efficiency (Eₚ) |
| ---------- | ---- | ----------------- | ------------------- | ------------ | --------------- |
| birds.jpg  | 0    | 5.60              | 1.84                | 3.04         | 0.38            |
| birds.jpg  | 1    | 5.73              | 1.73                | 3.31         | 0.41            |
| birds.jpg  | 64   | 45.14             | 8.31                | 5.43         | 0.68            |
| fish.jpg   | 0    | 548.74            | 151.95              | 3.61         | 0.45            |
| fish.jpg   | 1    | 568.97            | 147.39              | 3.86         | 0.48            |
| fish.jpg   | 64   | 5418.46           | 483.23              | 11.21        | 1.40            |
| lion.jpg   | 0    | 62.07             | 17.26               | 3.60         | 0.45            |
| lion.jpg   | 1    | 58.78             | 15.65               | 3.76         | 0.47            |
| lion.jpg   | 64   | 472.40            | 65.20               | 7.25         | 0.91            |
| snake.jpg  | 0    | 77.58             | 14.89               | 5.21         | 0.65            |
| snake.jpg  | 1    | 63.34             | 17.66               | 3.58         | 0.45            |
| snake.jpg  | 64   | 658.07            | 130.91              | 5.03         | 0.63            |
| view.jpg   | 0    | 136.22            | 34.85               | 3.91         | 0.49            |
| view.jpg   | 1    | 144.03            | 38.05               | 3.79         | 0.47            |
| view.jpg   | 64   | 1289.69           | 135.19              | 9.54         | 1.19            |


## 5. Discussion
Dari hasil pengujian, paralelisasi menggunakan AVX2 berhasil memberikan peningkatan kecepatan yang signifikan pada algoritma Sobel Edge Detection. Berikut beberapa analisis penting dari hasil pengujian: 

1. Efektivitas Berdasarkan Mode Operasi

    Peningkatan performa paling signifikan terlihat pada **Mode 64 (Multi-Level Threshold)**, dimana speedup tertinggi mencapai **11.21×** pada gambar fish.jpg. Hal ini terjadi karena Mode 64 memiliki beban komputasi yang jauh lebih besar dibandingkan Mode 0 dan Mode 1. Meskipun bagian multi-level thresholding tetap diproses secara serial, paralelisasi pada tahap konvolusi dan gradient magnitude  sudah meningkatkan speedup yang cukup besar karena operasi ini merupakan bottleneck utama dalam algoritma ini. Pada Mode 0 dan Mode 1 yang relatif ringan, speedup berada di kisaran **3-5×**. Meskipun lebih rendah dari Mode 64, hasil ini tetap menunjukkan efektivitas AVX2 karena kedua mode ini memiliki full parallelization hingga tahap thresholding.

2. Analisis Speedup dan Efisiensi
    
    Efisiensi yang diperoleh bervariasi antara **38-140%**, dengan rata-rata sekitar **60-70%** untuk sebagian besar test case. Konversi tipe data dari unsigned char (8-bit) ke int32 (32-bit) dan sebaliknya, serta konversi int32 ke float untuk operasi sqrt, menambah overhead dan mengurangi efisiensi. Piksel sisa yang kurang dari 8 di setiap akhir baris harus diproses secara serial sehingga mengurangi total gain dari paralelisasi.

3. Perbandingan dengan Pendekatan Lain
    
    AVX2 memiliki karakteristik yang berbeda dibandingkan dengan OpenMP dan Open MPI. Keunggulan utama AVX2 terletak pada overhead yang minimal karena paralelisasi terjadi pada level instruksi processor, tanpa perlu pembuatan thread seperti OpenMP atau komunikasi antar-process seperti MPI. Selain itu, AVX2 menghasilkan performa yang deterministik karena tidak ada race condition atau load imbalance, serta lebih efisien dalam penggunaan memori karena semua data berada dalam satu memory space. Namun, AVX2 juga memiliki keterbatasan. Degree of parallelism bersifat fixed, yaitu hanya 8 elemen untuk 256-bit register dan tidak dapat di-scale seperti menambah jumlah thread atau node pada OpenMP dan MPI. AVX2 juga terbatas pada operasi yang didukung oleh instruksi SIMD, dimana operasi kompleks seperti multi-level thresholding sulit untuk divektorisasi. Selain itu, implementasi AVX2 bergantung pada hardware yang mendukung, sementara OpenMP dan MPI lebih portable.

## 6. Conclusion
Implementasi AVX2 pada algoritma Sobel Edge Detection terbukti sangat efektif dalam meningkatkan kecepatan pemrosesan gambar. Melalui pemanfaatan instruksi SIMD, program dapat memproses 8 piksel secara simultan dalam satu instruksi sehingga menghasilkan speedup yang signifikan terutama pada mode dengan beban komputasi tinggi seperti multi-level thresholding. Hasil pengujian menunjukkan bahwa AVX2 mampu mencapai speedup hingga **11.21×** pada gambar berukuran besar dengan mode multi-level threshold, dan rata-rata **3-5×** untuk mode yang lebih ringan. Efisiensi yang diperoleh berkisar antara 38-140%. Dibandingkan dengan pendekatan paralelisasi lain seperti OpenMP (thread-level parallelism) dan Open MPI (process-level parallelism), AVX2 memiliki keunggulan berupa overhead yang minimal dan performa yang deterministik. Meskipun memiliki keterbatasan dalam degree of parallelism yang fixed (8 elemen), AVX2 masih sangat efektif untuk operasi yang bersifat data-parallel seperti pemrosesan gambar. 

Jadi kesimpulannya, AVX2 merupakan pilihan yang sangat baik untuk paralelisasi algoritma Sobel Edge Detection, khususnya untuk algoritma pemrosesan gambar berukuran besar dan memerlukan throughput tinggi dengan latency minimal.

## 7. References
- [IF3130 Parallel and Distributed Systems: Vectorization](https://edunexcontentprodhot.blob.core.windows.net/edunex/2025/79188-Parallel-and-Distributed-Systems-Parent-Class/365585-Shared-Memory-System/file/1759895089750_IF3130-05b-Vector-2025-tambahan?sv=2024-11-04&spr=https&st=2025-10-08T03%3A44%3A49Z&se=2027-10-08T03%3A44%3A49Z&sr=b&sp=r&sig=Lx1iPeGwKD%2FeJibBNAwt9g%2BanVcJ6wp2ieizkRj2sk4%3D&rsct=application%2Fpdf)
- [Intel Intrinsics Guide - AVX2](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- [Spesifikasi Tucil Sistem Paralel dan Terdistribusi 2025](https://docs.google.com/document/d/1tru-C48iswEWh8qn6rUzmhIsyPROxsuieCCyZ0RTtkY/edit?usp=sharing)

## 8. How to Run
### Compile
```bash
g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
```

### Run Single Test
```bash
./avx2 n input.jpg output.jpg  > output.txt
```

**Example:**
```bash
# Mode 0 (Gradient Magnitude)
./avx2 0 ../test_cases/birds.jpg output.jpg > output.txt
```

### Run All Tests
```bash
chmod +x test.sh
./test.sh
```

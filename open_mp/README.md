# Parallelization Report — Sobel Edge Detection with OpenMP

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
7. [References](#8-references)
8. [How to Run](#9-how-to-run)

## 1. Introduction
Tugas kecil ini bertujuan untuk menerapkan OpenMP dalam proses paralelisasi algoritma Sobel Edge Detection yang sebelumnya diimplementasikan secara serial. Algoritma Sobel digunakan untuk mendeteksi tepi pada citra dengan menghitung gradien intensitas piksel menggunakan dua kernel konvolusi 3×3(horizontal dan vertikal). Nilai gradien yang diperoleh dapat ditampilkan dalam tiga mode:
1. Mode 0 (Gradient Magnitude): menampilkan kekuatan gradien secara langsung dalam skala abu-abu.
2. Mode 1 (Binary Threshold – Inverted): menghasilkan citra biner berdasarkan nilai threshold tertentu.
3. Mode n (Multi-Level Threshold): membagi citra menjadi beberapa level intensitas berdasarkan sejumlah thresholds.

Tujuan utama dari penggunaan OpenMP adalah untuk mempercepat proses komputasi Sobel dengan membagi beban kerja piksel secara paralel pada beberapa thread menggunakan pendekatan **shared memory**, di mana seluruh thread berbagi ruang memori yang sama. Setiap thread memproses bagian citra berbeda tanpa perlu menyalin data antar thread.

## 2. Theory: Parallelizable Operations

Beberapa operasi dalam algoritma Sobel bersifat independen per piksel sehingga sangat cocok untuk diparalelkan dengan OpenMP. Bagian yang dapat diparalelkan, yaitu: 
- Perhitungan konvolusi Sobel (Gx dan Gy): setiap piksel dapat dihitung secara independen karena hanya bergantung pada tetangga 3×3 nya.
- Perhitungan magnitudo gradien (sqrt(sx² + sy²)) dan proses thresholding: Operasi ini juga dilakukan per piksel dan tidak memiliki dependensi data antar piksel, sehingga dapat dieksekusi secara paralel.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Pendekatan yang digunakan adalah **data parallelism** dengan memanfaatkan direktif OpenMP ```#pragma omp parallel for```. Pada pendekatan ini, data dibagi menjadi beberapa bagian yang dapat diproses secara bersamaan oleh beberapa thread, sehingga setiap thread mengerjakan bagian data yang berbeda secara paralel. Seluruh piksel pada citra dibagi di antara sejumlah thread yang tersedia secara otomatis. Setiap thread memproses subset baris gambar yang berbeda. Penggunaan collapse(2) memastikan bahwa dua loop (x dan y) digabung menjadi satu domain iterasi besar sehingga pembagian pekerjaan antar thread menjadi lebih merata. schedule(static) digunakan untuk mendistribusikan iterasi loop secara tetap dan seimbang ke seluruh thread di awal eksekusi. Jenis schedule ini dipilih karena setiap piksel pada algoritma Sobel memiliki beban komputasi yang seragam, sehingga static scheduling dapat meminimalkan overhead penjadwalan dan menghasilkan efisiensi yang lebih tinggi dibandingkan mode dinamis.

```cpp
#pragma omp parallel for collapse(2) schedule(static)
```

### 3.2 Code Modifications

Berikut perubahan yang dilakukan terhadap kode program serial.

Sebelum

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```

Sesudah

```cpp
// Paralel version with OpenMP
#pragma omp parallel for collapse(2) schedule(static)
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```

## 4. Results and Evaluation

### 4.1 Correctness

Implementasi OpenMP menghasilkan citra yang identik dengan versi serial untuk semua mode operasi. Berikut dapat dilihat hasil citra versi serial dan paralel.

| Input Image                       | mode | Serial Output                           | Parallel Output                         |
| --------------------------------- | ---- | --------------------------------------- | --------------------------------------- |
| ![input](../test_cases/birds.jpg) | 0    | ![serial](./output-serial/birds-0.jpg)  | ![parallel](./output-mp/birds-0-2.jpg)  |
| ![input](../test_cases/birds.jpg) | 1    | ![serial](./output-serial/birds-1.jpg)  | ![parallel](./output-mp/birds-1-2.jpg)  |
| ![input](../test_cases/birds.jpg) | 64   | ![serial](./output-serial/birds-64.jpg) | ![parallel](./output-mp/birds-64-2.jpg) |
| ![input](../test_cases/fish.jpg)  | 0    | ![serial](./output-serial/fish-0.jpg)   | ![parallel](./output-mp/fish-0-2.jpg)   |
| ![input](../test_cases/fish.jpg)  | 1    | ![serial](./output-serial/fish-1.jpg)   | ![parallel](./output-mp/fish-1-2.jpg)   |
| ![input](../test_cases/fish.jpg)  | 64   | ![serial](./output-serial/fish-64.jpg)  | ![parallel](./output-mp/fish-64-2.jpg)  |
| ![input](../test_cases/lion.jpg)  | 0    | ![serial](./output-serial/lion-0.jpg)   | ![parallel](./output-mp/lion-0-2.jpg)   |
| ![input](../test_cases/lion.jpg)  | 1    | ![serial](./output-serial/lion-1.jpg)   | ![parallel](./output-mp/lion-1-2.jpg)   |
| ![input](../test_cases/lion.jpg)  | 64   | ![serial](./output-serial/lion-64.jpg)  | ![parallel](./output-mp/lion-64-2.jpg)  |
| ![input](../test_cases/snake.jpg) | 0    | ![serial](./output-serial/snake-0.jpg)  | ![parallel](./output-mp/snake-0-2.jpg)  |
| ![input](../test_cases/snake.jpg) | 1    | ![serial](./output-serial/snake-1.jpg)  | ![parallel](./output-mp/snake-1-2.jpg)  |
| ![input](../test_cases/snake.jpg) | 64   | ![serial](./output-serial/snake-64.jpg) | ![parallel](./output-mp/snake-64-2.jpg) |
| ![input](../test_cases/view.jpg)  | 0    | ![serial](./output-serial/view-0.jpg)   | ![parallel](./output-mp/view-0-2.jpg)   |
| ![input](../test_cases/view.jpg)  | 1    | ![serial](./output-serial/view-1.jpg)   | ![parallel](./output-mp/view-1-2.jpg)   |
| ![input](../test_cases/view.jpg)  | 64   | ![serial](./output-serial/view-64.jpg)  | ![parallel](./output-mp/view-64-2.jpg)  |

### 4.2 Performance Comparison

#### Serial Version

| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 0    | 3.18            | 2.72                 | 1.35             | 7.25            |
| birds.jpg  | 1    | 1.35            | 2.74                 | 1.01             | 5.10            |
| birds.jpg  | 64   | 1.38            | 60.84                | 1.96             | 64.18           |
| fish.jpg   | 0    | 142.80          | 318.74               | 88.95            | 550.49          |
| fish.jpg   | 1    | 134.52          | 293.75               | 81.95            | 510.22          |
| fish.jpg   | 64   | 135.78          | 6224.34              | 88.87            | 6448.99         |
| lion.jpg   | 0    | 12.24           | 30.78                | 9.95             | 52.97           |
| lion.jpg   | 1    | 12.19           | 30.76                | 9.52             | 52.47           |
| lion.jpg   | 64   | 11.97           | 688.85               | 9.75             | 710.57          |
| snake.jpg  | 0    | 15.40           | 32.27                | 10.34            | 58.01           |
| snake.jpg  | 1    | 13.43           | 30.98                | 10.73            | 55.14           |
| snake.jpg  | 64   | 13.33           | 696.77               | 10.59            | 720.69          |
| view.jpg   | 0    | 32.23           | 72.66                | 23.33            | 128.22          |
| view.jpg   | 1    | 31.24           | 73.11                | 21.66            | 126.01          |
| view.jpg   | 64   | 31.13           | 1581.15              | 22.68            | 1634.96         |

#### Parallel Version

| Image Name | Mode | Thread Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ---- | ------------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 0    | 2             | 1.26            | 1.50                 | 1.15             | 3.91            |
| birds.jpg  | 0    | 4             | 1.25            | 0.81                 | 1.11             | 3.17            |
| birds.jpg  | 0    | 8             | 1.31            | 0.74                 | 1.11             | 3.16            |
| birds.jpg  | 1    | 2             | 1.23            | 1.52                 | 1.07             | 3.82            |
| birds.jpg  | 1    | 4             | 1.31            | 0.80                 | 1.12             | 3.23            |
| birds.jpg  | 1    | 8             | 1.35            | 0.73                 | 1.12             | 3.20            |
| birds.jpg  | 64   | 2             | 1.31            | 23.80                | 1.14             | 26.25           |
| birds.jpg  | 64   | 4             | 1.37            | 14.05                | 1.18             | 16.60           |
| birds.jpg  | 64   | 8             | 1.36            | 10.80                | 1.25             | 13.41           |
| fish.jpg   | 0    | 2             | 123.52          | 149.84               | 94.23            | 367.59          |
| fish.jpg   | 0    | 4             | 124.79          | 79.22                | 94.58            | 298.59          |
| fish.jpg   | 0    | 8             | 124.97          | 62.89                | 94.50            | 282.36          |
| fish.jpg   | 1    | 2             | 124.85          | 151.52               | 86.44            | 362.81          |
| fish.jpg   | 1    | 4             | 125.80          | 78.30                | 85.75            | 289.85          |
| fish.jpg   | 1    | 8             | 124.86          | 60.54                | 85.99            | 271.39          |
| fish.jpg   | 64   | 2             | 124.42          | 2385.38              | 94.46            | 2604.26         |
| fish.jpg   | 64   | 4             | 125.26          | 1291.35              | 94.18            | 1510.79         |
| fish.jpg   | 64   | 8             | 127.21          | 860.07               | 94.19            | 1081.47         |
| lion.jpg   | 0    | 2             | 10.78           | 15.86                | 10.18            | 36.82           |
| lion.jpg   | 0    | 4             | 10.78           | 8.29                 | 10.17            | 29.24           |
| lion.jpg   | 0    | 8             | 10.81           | 6.83                 | 10.18            | 27.82           |
| lion.jpg   | 1    | 2             | 10.81           | 15.87                | 9.87             | 36.55           |
| lion.jpg   | 1    | 4             | 10.77           | 8.21                 | 9.82             | 28.80           |
| lion.jpg   | 1    | 8             | 10.80           | 6.86                 | 9.77             | 27.43           |
| lion.jpg   | 64   | 2             | 10.77           | 255.02               | 10.33            | 276.12          |
| lion.jpg   | 64   | 4             | 10.76           | 134.89               | 10.22            | 155.87          |
| lion.jpg   | 64   | 8             | 10.82           | 94.90                | 10.14            | 115.86          |
| snake.jpg  | 0    | 2             | 12.55           | 16.57                | 10.91            | 40.03           |
| snake.jpg  | 0    | 4             | 12.53           | 8.64                 | 10.81            | 31.98           |
| snake.jpg  | 0    | 8             | 12.43           | 6.91                 | 10.95            | 30.29           |
| snake.jpg  | 1    | 2             | 12.34           | 15.77                | 11.10            | 39.21           |
| snake.jpg  | 1    | 4             | 12.61           | 12.59                | 11.13            | 36.33           |
| snake.jpg  | 1    | 8             | 12.42           | 6.79                 | 11.05            | 30.26           |
| snake.jpg  | 64   | 2             | 12.35           | 267.24               | 11.04            | 290.63          |
| snake.jpg  | 64   | 4             | 12.37           | 137.20               | 10.91            | 160.48          |
| snake.jpg  | 64   | 8             | 12.41           | 102.41               | 10.84            | 125.66          |
| view.jpg   | 0    | 2             | 27.71           | 36.72                | 23.62            | 88.05           |
| view.jpg   | 0    | 4             | 27.76           | 18.85                | 23.87            | 70.48           |
| view.jpg   | 0    | 8             | 27.77           | 15.80                | 24.13            | 67.70           |
| view.jpg   | 1    | 2             | 27.81           | 37.45                | 22.53            | 87.79           |
| view.jpg   | 1    | 4             | 27.75           | 19.67                | 22.51            | 69.93           |
| view.jpg   | 1    | 8             | 28.20           | 16.71                | 22.89            | 67.80           |
| view.jpg   | 64   | 2             | 27.87           | 642.46               | 23.96            | 694.29          |
| view.jpg   | 64   | 4             | 28.09           | 310.64               | 24.23            | 362.96          |
| view.jpg   | 64   | 8             | 28.13           | 230.91               | 23.95            | 282.99          |

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Threads

| Image Name | Mode | Thread Number | Serial Proc. (ms) | Parallel Proc. (ms) | Speedup (Sₚ) | Efficiency (Eₚ) |
| ---------- | ---- | ------------- | ----------------- | ------------------- | ------------ | --------------- |
| birds.jpg  | 0    | 2             | 2.72              | 1.50                | 1.81         | 0.91            |
| birds.jpg  | 0    | 4             | 2.72              | 0.81                | 3.36         | 0.84            |
| birds.jpg  | 0    | 8             | 2.72              | 0.74                | 3.68         | 0.46            |
| birds.jpg  | 1    | 2             | 2.74              | 1.52                | 1.80         | 0.90            |
| birds.jpg  | 1    | 4             | 2.74              | 0.80                | 3.43         | 0.86            |
| birds.jpg  | 1    | 8             | 2.74              | 0.73                | 3.75         | 0.47            |
| birds.jpg  | 64   | 2             | 60.84             | 23.80               | 2.56         | 1.28            |
| birds.jpg  | 64   | 4             | 60.84             | 14.05               | 4.33         | 1.08            |
| birds.jpg  | 64   | 8             | 60.84             | 10.80               | 5.63         | 0.70            |
| fish.jpg   | 0    | 2             | 318.74            | 149.84              | 2.13         | 1.07            |
| fish.jpg   | 0    | 4             | 318.74            | 79.22               | 4.02         | 1.00            |
| fish.jpg   | 0    | 8             | 318.74            | 62.89               | 5.07         | 0.63            |
| fish.jpg   | 1    | 2             | 293.75            | 151.52              | 1.94         | 0.97            |
| fish.jpg   | 1    | 4             | 293.75            | 78.30               | 3.75         | 0.94            |
| fish.jpg   | 1    | 8             | 293.75            | 60.54               | 4.85         | 0.61            |
| fish.jpg   | 64   | 2             | 6224.34           | 2385.38             | 2.61         | 1.31            |
| fish.jpg   | 64   | 4             | 6224.34           | 1291.35             | 4.82         | 1.21            |
| fish.jpg   | 64   | 8             | 6224.34           | 860.07              | 7.24         | 0.91            |
| lion.jpg   | 0    | 2             | 30.78             | 15.86               | 1.94         | 0.97            |
| lion.jpg   | 0    | 4             | 30.78             | 8.29                | 3.71         | 0.93            |
| lion.jpg   | 0    | 8             | 30.78             | 6.83                | 4.50         | 0.56            |
| lion.jpg   | 1    | 2             | 30.76             | 15.87               | 1.94         | 0.97            |
| lion.jpg   | 1    | 4             | 30.76             | 8.21                | 3.75         | 0.94            |
| lion.jpg   | 1    | 8             | 30.76             | 6.86                | 4.48         | 0.56            |
| lion.jpg   | 64   | 2             | 688.85            | 255.02              | 2.70         | 1.35            |
| lion.jpg   | 64   | 4             | 688.85            | 134.89              | 5.10         | 1.28            |
| lion.jpg   | 64   | 8             | 688.85            | 94.90               | 7.26         | 0.91            |
| snake.jpg  | 0    | 2             | 32.27             | 16.57               | 1.95         | 0.97            |
| snake.jpg  | 0    | 4             | 32.27             | 8.64                | 3.73         | 0.93            |
| snake.jpg  | 0    | 8             | 32.27             | 6.91                | 4.67         | 0.58            |
| snake.jpg  | 1    | 2             | 30.98             | 15.77               | 1.96         | 0.98            |
| snake.jpg  | 1    | 4             | 30.98             | 12.59               | 2.46         | 0.61            |
| snake.jpg  | 1    | 8             | 30.98             | 6.79                | 4.56         | 0.57            |
| snake.jpg  | 64   | 2             | 696.77            | 267.24              | 2.61         | 1.31            |
| snake.jpg  | 64   | 4             | 696.77            | 137.20              | 5.08         | 1.27            |
| snake.jpg  | 64   | 8             | 696.77            | 102.41              | 6.80         | 0.85            |
| view.jpg   | 0    | 2             | 72.66             | 36.72               | 1.98         | 0.99            |
| view.jpg   | 0    | 4             | 72.66             | 18.85               | 3.85         | 0.96            |
| view.jpg   | 0    | 8             | 72.66             | 15.80               | 4.60         | 0.57            |
| view.jpg   | 1    | 2             | 73.11             | 37.45               | 1.95         | 0.98            |
| view.jpg   | 1    | 4             | 73.11             | 19.67               | 3.72         | 0.93            |
| view.jpg   | 1    | 8             | 73.11             | 16.71               | 4.38         | 0.55            |
| view.jpg   | 64   | 2             | 1581.15           | 642.46              | 2.46         | 1.23            |
| view.jpg   | 64   | 4             | 1581.15           | 310.64              | 5.09         | 1.27            |
| view.jpg   | 64   | 8             | 1581.15           | 230.91              | 6.85         | 0.86            |

## 5. Discussion
Dari hasil pengujian, paralelisasi menggunakan OpenMP berhasil memberikan peningkatan kecepatan yang cukup signifikan. Dari hasil pengujian pada poin 4, terdapat beberapa hal penting yang dapat dianalisis.
1. Efektivitas Berdasarkan Beban Kerja:

    Peningkatan performa paling terasa pada mode dengan beban komputasi besar seperti multi-level thresholding (Mode 64). Pada mode ini, speedup tertinggi mencapai 7.26×, sedangkan pada Mode 0 dan Mode 1 yang relatif ringan peningkatannya berada di kisaran 4–5×. Hasil ini menunjukkan bahwa semakin besar beban komputasi yang harus diproses, semakin besar juga manfaat paralelisasi karena overhead pembuatan dan sinkronisasi thread menjadi lebih kecil dibandingkan total waktu komputasi. 

2. Analisis Speedup dan Efisiensi
    
    Efisiensi tertinggi diperoleh ketika menggunakan 2 hingga 4 thread, di mana beban kerja masih terbagi secara optimal. Namun, saat jumlah thread meningkat menjadi 8, efisiensi mulai menurun ke kisaran 0.6–0.9. Penurunan ini dapat terjadi akibat diminishing returns, yaitu kondisi ketika penambahan jumlah thread tidak lagi memberikan peningkatan kecepatan yang sebanding karena munculnya overhead tambahan untuk sinkronisasi dan manajemen thread.

3. Pemilihan Jenis Schedule Paralelisasi
    
    Penggunaan schedule(static) sangat tepat karena setiap piksel memiliki beban komputasi yang identik, sehingga pembagian tugas di awal sudah cukup efisien tanpa perlu mekanisme penjadwalan dinamis yang justru dapat menambah overhead. Selain itu, hasil pengujian juga menunjukkan bahwa penggunaan schedule(static) menghasilkan waktu pemrosesan yang lebih cepat dibandingkan schedule(dynamic), sehingga pilihan ini menjadi yang paling optimal untuk kasus ini.

## 6. Conclusion
Implementasi OpenMP pada algoritma Sobel Edge Detection terbukti mampu mempercepat proses pemrosesan gambar secara signifikan tanpa mengubah hasil akhir. Melalui pemanfaatan direktif ```#pragma omp parallel for```, beban kerja dapat didistribusikan dengan baik ke beberapa thread pada arsitektur shared memory sehingga proses konvolusi dan perhitungan gradien dapat berjalan secara paralel. Peningkatan performa paling besar terjadi pada mode multi-level thresholding, di mana beban komputasi per piksel lebih tinggi dengan speedup yang mencapai 7.26× saat dijalankan dengan 8 thread. Hasil ini menunjukkan bahwa OpenMP merupakan pendekatan yang efektif, ringan, dan skalabel untuk mempercepat algoritma pemrosesan gambar seperti Sobel Edge Detection.

## 7. References

- [IF3130 Parallel and Distributed Systems: Shared Memory System](https://cdn-edunex.itb.ac.id/38097-Parallel-and-Distributed-Systems-Parallel-Class/73156-Shared-Memory-System/1644373310833_IF3230-04-SharedMemory-2022.pdf)
- [IF3130 Parallel and Distributed Systems: Shared Memory System - OpenMP](https://cdn-edunex.itb.ac.id/38097-Parallel-and-Distributed-Systems-Parallel-Class/73156-Shared-Memory-System/1644375788982_IF3230-05-SharedMemoryOpenMP-2022.pdf)
- [Spesifikasi Tucil Sistem Paralel dan Terdistribusi 2025](https://docs.google.com/document/d/1tru-C48iswEWh8qn6rUzmhIsyPROxsuieCCyZ0RTtkY/edit?usp=sharing)
- [OpenMP Documentation](https://www.openmp.org/specifications/)

## 8. How to Run

### Compile
```bash
g++ mp.cpp -fopenmp -o mp `pkg-config --cflags --libs opencv4`
```

### Run
```bash
./test.sh
```

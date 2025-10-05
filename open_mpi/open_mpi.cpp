#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>

// image struct
struct Image
{
    int w, h;
    std::vector<unsigned char> p;
    unsigned char &at(int x, int y) { return p[y * w + x]; }
    const unsigned char &at(int x, int y) const { return p[y * w + x]; }
};

// ini buat iamge load dan save (yang diproses jpg), ini mau di serial atau paralel gaadabedanya
Image loadJPG(const std::string &f)
{
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if (mat.empty())
        throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for (int y = 0; y < mat.rows; y++)
        for (int x = 0; x < mat.cols; x++)
            img.at(x, y) = mat.at<uchar>(y, x);
    return img;
}

void saveJPG(const Image &img, const std::string &f)
{
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++)
            mat.at<uchar>(y, x) = img.at(x, y);
    cv::imwrite(f, mat);
}

// Helper function untuk menghitung pembagian baris per rank
// Hitung jumlah baris per rank (block-cyclic)
static inline void compute_row_splits(
    int H,                           // input: tinggi gambar
    int P,                           // input: jumlah rank
    std::vector<int> &rows_per_rank, // output: jumlah baris per rank
    std::vector<int> &row_offsets)   // output: offset baris per rank
{
    rows_per_rank.resize(P);
    row_offsets.resize(P);
    int base = H / P;
    int rem = H % P;
    int off = 0;
    for (int r = 0; r < P; ++r)
    {
        rows_per_rank[r] = base + (r < rem ? 1 : 0);
        row_offsets[r] = off;
        off += rows_per_rank[r];
    }
}

// fungsi utama, untuk sobel di local segment
// Terapkan Sobel + thresholding pada segmen lokal (dengan halo)
// local_with_halo: (local_rows+2) x W, indeks baris 0 dan local_rows+1 adalah halo
// local_out: hasil untuk local_rows x W
void sobel_local(
    const std::vector<unsigned char> &local_with_halo, // input: data lokal dengan halo
    int local_rows,                                    // input: jumlah baris lokal (tanpa halo)
    int W,                                             // input: lebar gambar
    int H,                                             // input: tinggi gambar
    int global_row_offset,                             // input: offset baris global untuk baris lokal pertama
    int mode,                                          // input: mode (0, 1, atau 2)
    const std::vector<int> &thresholds,                // input: threshold(s) untuk mode 1 atau 2
    std::vector<unsigned char> &local_out)             // output: hasil lokal
{
    int Gx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}};
    int Gy[3][3] = {
        {1, 2, 1},
        {0, 0, 0},
        {-1, -2, -1}};

    // helper lambda untuk akses piksel dengan halo
    // LH = "local with halo"
    auto LH = [&](int x, int y) -> unsigned char
    {
        // y di [0 .. local_rows+1], x di [0 .. W-1]
        return local_with_halo[y * W + x];
    };

    local_out.resize(local_rows * W);
    // Default: kopi lokal (agar border tak dihitung tetap sama seperti input)
    // Kita salin dari baris 1..local_rows (tanpa halo) ke local_out
    for (int r = 0; r < local_rows; ++r)
    {
        for (int x = 0; x < W; ++x)
        {
            local_out[r * W + x] = LH(x, r + 1);
        }
    }

    // Siapkan level untuk mode multi-level
    std::vector<int> levels;
    if (mode == 2)
    {
        int bins = (int)thresholds.size() + 1;
        levels.resize(bins);
        for (int i = 0; i < bins; ++i)
        {
            levels[i] = (255 * i) / (bins - 1);
        }
    }

    // Konvolusi. y_local_halo: 1..local_rows (baris nyata), pakai tetangga y-1..y+1
    for (int yl = 1; yl <= local_rows; ++yl)
    {
        int y_global = global_row_offset + (yl - 1);
        // Lewati baris global pertama & terakhir (butuh tetangga atas/bawah)
        if (y_global <= 0 || y_global >= H - 1)
            continue;

        for (int x = 1; x < W - 1; ++x)
        {
            int sx = 0, sy = 0;
            // kernel 3x3
            for (int ky = -1; ky <= 1; ++ky)
            {
                for (int kx = -1; kx <= 1; ++kx)
                {
                    int px = LH(x + kx, yl + ky);
                    sx += px * Gx[ky + 1][kx + 1];
                    sy += px * Gy[ky + 1][kx + 1];
                }
            }
            int g = (int)std::sqrt((double)(sx * sx + sy * sy));

            unsigned char outv = 0;
            if (mode == 0)
            {
                outv = (g > 255) ? 255 : (unsigned char)g;
            }
            else if (mode == 1)
            {
                outv = (g > thresholds[0]) ? 0 : 255;
            }
            else
            { // mode 2: multi-level
                int idx = 0;
                while (idx < (int)thresholds.size() && g > thresholds[idx])
                    idx++;
                outv = (unsigned char)levels[idx];
            }
            local_out[(yl - 1) * W + x] = outv;
        }
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 4)
    {
        if (rank == 0)
        {
            std::cerr << "Usage: ./main n input.jpg output.jpg > output.txt\n";
        }
        MPI_Finalize();
        return 1;
        // stop di sini karena args kurang
    }

    int n = std::stoi(argv[1]);
    std::string inputFile = argv[2];
    std::string outputFile = argv[3];
    if (n < 0)
    {
        if (rank == 0)
            std::cerr << "Error: n must be greater than or equal to 0\n";
        MPI_Finalize();
        return 1;
        // stop di sini karena n tidak valid
    }

    int mode;
    std::vector<int> thresholds;
    if (n == 0)
    {
        mode = 0; // gradient magnitude
    }
    else if (n == 1)
    {
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    }
    else
    {
        mode = 2; // multi-level thresholds
        for (int i = 1; i < n; i++)
        {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }

    // I/O hanya di rank 0
    // hitung waktu input & output di rank 0
    long long tInput = 0, tOutput = 0;
    Image img;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (rank == 0)
    {
        auto i0 = std::chrono::high_resolution_clock::now();
        img = loadJPG(inputFile);
        auto i1 = std::chrono::high_resolution_clock::now();
        tInput = std::chrono::duration_cast<std::chrono::milliseconds>(i1 - i0).count();
    }

    // karena hanya rank 0 yang pegang img, kita perlu broadcast
    // data yang depent dari img

    // broadcast dimensi, mode, thresholds ke semua rank
    int W = 0, H = 0;
    if (rank == 0)
    {
        W = img.w;
        H = img.h;
    }
    // suruh rank 0 broadcast W, H, mode, thresholds
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int th_sz = (int)thresholds.size();
    MPI_Bcast(&th_sz, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0)
        thresholds.resize(th_sz);
    if (th_sz > 0)
    {
        MPI_Bcast(thresholds.data(), th_sz, MPI_INT, 0, MPI_COMM_WORLD);
    }

    // hitung pembagian baris
    std::vector<int> rows_per_rank, row_offsets;
    compute_row_splits(H, P, rows_per_rank, row_offsets);

    // counts & displs (dalam JUMLAH PIXEL = rows * W) untuk Scatterv/Gatherv
    std::vector<int> sendcounts(P), displs(P);
    for (int r = 0; r < P; ++r)
    {
        sendcounts[r] = rows_per_rank[r] * W;
        displs[r] = row_offsets[r] * W;
    }

    // ---------- TIMING: Processing (scatter + halo + sobel + gather) ----------
    MPI_Barrier(MPI_COMM_WORLD); // tunggu semua process menyentuh baris ini, baru lanjut
    auto p0 = std::chrono::high_resolution_clock::now();

    // Scatter segmen (tanpa halo)
    std::vector<unsigned char> local_in(sendcounts[rank]);
    MPI_Scatterv(
        (rank == 0 ? img.p.data() : nullptr), sendcounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
        local_in.data(), sendcounts[rank], MPI_UNSIGNED_CHAR,
        0, MPI_COMM_WORLD);

    // Buat buffer dengan halo atas & bawah
    int local_rows = rows_per_rank[rank];
    std::vector<unsigned char> local_with_halo((local_rows + 2) * W, 0);

    // Copy isi lokal ke baris 1..local_rows
    for (int r = 0; r < local_rows; ++r)
    {
        std::copy(local_in.begin() + r * W, local_in.begin() + (r + 1) * W,
                  local_with_halo.begin() + (r + 1) * W);
    }

    // Halo exchange (skip kalau di ujung)
    const int up = rank - 1;
    const int down = rank + 1;
    // Terima halo atas dari rank-1, kirim baris pertama ke rank-1
    if (up >= 0 && local_rows > 0)
    {
        MPI_Sendrecv(local_in.data(), W, MPI_UNSIGNED_CHAR, up, 100,
                     local_with_halo.data(), W, MPI_UNSIGNED_CHAR, up, 101,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    // Terima halo bawah dari rank+1, kirim baris terakhir ke rank+1
    if (down < P && local_rows > 0)
    {
        MPI_Sendrecv(local_in.data() + (local_rows - 1) * W, W, MPI_UNSIGNED_CHAR, down, 101,
                     local_with_halo.data() + (local_rows + 1) * W, W, MPI_UNSIGNED_CHAR, down, 100,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Konvolusi Sobel pada segmen lokal
    std::vector<unsigned char> local_out;
    sobel_local(local_with_halo, local_rows, W, H, row_offsets[rank],
                mode, thresholds, local_out);

    // Gather hasil ke rank 0
    Image res;
    if (rank == 0)
    {
        res.w = W;
        res.h = H;
        res.p.resize(W * H);
    }
    MPI_Gatherv(local_out.data(), sendcounts[rank], MPI_UNSIGNED_CHAR,
                (rank == 0 ? res.p.data() : nullptr), sendcounts.data(), displs.data(),
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto p1 = std::chrono::high_resolution_clock::now();
    long long tProc_local_ms = std::chrono::duration_cast<std::chrono::milliseconds>(p1 - p0).count();

    // Ambil maksimum waktu processing di semua rank (bottleneck)
    long long tProc = 0;
    MPI_Reduce(&tProc_local_ms, &tProc, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    // ---------- TIMING: Output ----------
    if (rank == 0)
    {
        auto o0 = std::chrono::high_resolution_clock::now();
        saveJPG(res, outputFile);
        auto o1 = std::chrono::high_resolution_clock::now();
        tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(o1 - o0).count();

        std::cout << "================ Sobel Edge Detection ================\n";
        std::cout << "Program Type : MPI (Distributed, P=" << P << ")\n";
        std::cout << "------------------------------------------------------\n";

        std::cout << "Mode         : " << mode << "\n";
        if (!thresholds.empty())
        {
            std::cout << "Threshold(s) : ";
            for (auto t : thresholds)
                std::cout << t << " ";
            std::cout << "\n";
        }
        std::cout << "Timing (ms)\n";
        std::cout << "  Input      : " << tInput << "\n";
        std::cout << "  Processing : " << tProc << "\n";
        std::cout << "  Output     : " << tOutput << "\n";
        std::cout << "======================================================\n";
    }

    MPI_Finalize();
    return 0;
}

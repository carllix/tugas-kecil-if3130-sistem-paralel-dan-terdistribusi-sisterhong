#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <iomanip>
#include <immintrin.h>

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

// implementasi algorimta nya
Image sobel(const Image &in, int mode, const std::vector<int> &thresholds)
{
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};
    Image out = in;

    for (int y = 1; y < in.h - 1; y++)
    {
        int x = 1;

        // Process 8 pixel sekaligus selama masih ada 8 piksel tersisa
        for (; x <= in.w - 1 - 8; x += 8)
        {
            __m256i gx_vec = _mm256_setzero_si256();
            __m256i gy_vec = _mm256_setzero_si256();

            // Terapkan Konvulsi kernel 3x3 pada 8 pixel sekaligus
            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    // Load 8 pixel dari gambar input
                    __m128i pixels_128 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(&in.p[(y + ky) * in.w + (x + kx)]));

                    // Convert 8 pixel menjadi 8 integer 32-bit
                    __m256i pixels = _mm256_cvtepu8_epi32(pixels_128);

                    int gx_coef = Gx[ky + 1][kx + 1];
                    int gy_coef = Gy[ky + 1][kx + 1];
                    
                    // Kalikan 8 pixel dangan koefisien kernelnya
                    __m256i gx_mul = _mm256_mullo_epi32(pixels, _mm256_set1_epi32(gx_coef));
                    __m256i gy_mul = _mm256_mullo_epi32(pixels, _mm256_set1_epi32(gy_coef));
                    
                    // Akumulasi hasil perkalian
                    gx_vec = _mm256_add_epi32(gx_vec, gx_mul);
                    gy_vec = _mm256_add_epi32(gy_vec, gy_mul);
                }
            }

            // Extract dari register SIMD ke array biasa
            int gx_arr[8], gy_arr[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(gx_arr), gx_vec);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(gy_arr), gy_vec);

            // Hitung gradient magnitude untuk setiap pixel
            for (int i = 0; i < 8; i++)
            {
                int sx = gx_arr[i];
                int sy = gy_arr[i];
                int g = std::sqrt(sx * sx + sy * sy);

                if (mode == 0)
                {
                    out.at(x + i, y) = (g > 255) ? 255 : g;
                }
                else if (mode == 1)
                {
                    out.at(x + i, y) = (g > thresholds[0]) ? 0 : 255;
                }
                else
                {
                    int bins = thresholds.size() + 1;
                    std::vector<int> levels(bins);
                    for (int j = 0; j < bins; j++)
                    {
                        levels[j] = (255 * j) / (bins - 1);
                    }
                    int idx = 0;
                    while (idx < thresholds.size() && g > thresholds[idx])
                        idx++;
                    out.at(x + i, y) = levels[idx];
                }
            }
        }

        // Process sisa pixel dengan serial biasa
        for (; x < in.w - 1; x++)
        {
            int sx = 0, sy = 0;
            for (int ky = -1; ky <= 1; ky++)
                for (int kx = -1; kx <= 1; kx++)
                {
                    int px = in.at(x + kx, y + ky);
                    sx += px * Gx[ky + 1][kx + 1];
                    sy += px * Gy[ky + 1][kx + 1];
                }
            int g = std::sqrt(sx * sx + sy * sy);

            if (mode == 0)
            {
                out.at(x, y) = (g > 255) ? 255 : g;
            }
            else if (mode == 1)
            {
                out.at(x, y) = (g > thresholds[0]) ? 0 : 255;
            }
            else
            {
                int bins = thresholds.size() + 1;
                std::vector<int> levels(bins);
                for (int i = 0; i < bins; i++)
                {
                    levels[i] = (255 * i) / (bins - 1);
                }
                int idx = 0;
                while (idx < thresholds.size() && g > thresholds[idx])
                    idx++;
                out.at(x, y) = levels[idx];
            }
        }
    }
    return out;
}

int main(int argc, char *argv[])
{
    if (argc < 4)
    {
        std::cerr << "Usage :./ avx2 n input.jpg output.jpg > output.txt\n ";
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile = argv[2];
    std::string outputFile = argv[3];

    if (n < 0)
    {
        std::cerr << "Error: n must be greater than or equal to 0\n";
        return 1;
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
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++)
        {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img = loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();
    Image res = sobel(img, mode, thresholds);
    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res, outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto tProc = std::chrono::duration<double, std::milli>(t2 - t1).count();
    auto tOutput = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "================ Sobel Edge Detection ================\n";
    std::cout << "Program Type : AVX2\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty())
    {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds)
            std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Input      : " << tInput << "\n";
    std::cout << "  Processing : " << tProc << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
}
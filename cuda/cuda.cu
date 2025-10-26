#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <iomanip>
#include <cuda_runtime.h>

// image struct
struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

// ini buat iamge load dan save (yang diproses jpg), ini mau di serial atau paralel gaadabedanya
Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

// implementasi algoritma nya
__global__ void sobel(const unsigned char *in, unsigned char *out,int w, int h,int mode,int *thresholds,int numThresholds) 
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;        
    // edge pixels
    if (x==0 || y==0 || x==w-1 || y==h-1){
        out[y*w + x] = in[y*w + x];      
        return;
    }

    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};

    int sx = 0, sy = 0;

    for (int ky=-1; ky<=1; ky++) {
        for (int kx=-1; kx<=1; kx++) {
            int px = in[(y+ky)*w + (x+kx)];
            sx += px * Gx[ky+1][kx+1];
            sy += px * Gy[ky+1][kx+1];
        }
    }
    
    int g = (int)sqrtf((float)(sx*sx + sy*sy));
    if (g > 255) g = 255;

    if (mode == 0) {
        if (g > 255) g = 255;
        out[y*w + x] = g;
    } else if (mode == 1) {
        out[y*w + x] = (g > thresholds[0]) ? 0 : 255;
    } else {
        int idx = 0;
        while (idx < numThresholds && g > thresholds[idx]) idx++;
        int bins = numThresholds + 1;
        int level = (255 * idx) / (bins - 1);
        out[y*w + x] = level;
    }
}


int main(int argc,char*argv[]){
    if(argc<4){
        std::cerr<<"Usage: ./cuda n input.jpg output.jpg > output.txt\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile  = argv[2];
    std::string outputFile = argv[3];

    if (n < 0) {
        std::cerr<<"Error: n must be greater than or equal to 0\n";
        return 1;
    }

    
    int mode;
    std::vector<int> thresholds;
    
    if (n == 0) {
        mode = 0; // gradient magnitude
    } else if (n == 1) {
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    } else {
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++) {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img=loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();

    int imgSize = img.w * img.h;

    unsigned char *d_in, *d_out;
    int *d_thresholds;
    cudaMalloc(&d_in,  imgSize);
    cudaMalloc(&d_out, imgSize);

    if (!thresholds.empty())
        cudaMalloc(&d_thresholds, thresholds.size() * sizeof(int));

    cudaMemcpy(d_in, img.p.data(), imgSize, cudaMemcpyHostToDevice);
    if (!thresholds.empty())
        cudaMemcpy(d_thresholds, thresholds.data(), thresholds.size() * sizeof(int), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((img.w + block.x - 1) / block.x, (img.h + block.y - 1) / block.y);

    // warm-up run
    sobel<<<grid, block>>>(d_in, d_out, img.w, img.h, mode, d_thresholds, thresholds.size());
    cudaDeviceSynchronize();

    auto tb = std::chrono::high_resolution_clock::now();
    sobel<<<grid, block>>>(d_in, d_out, img.w, img.h, mode, d_thresholds, thresholds.size());
    cudaDeviceSynchronize();
    auto ta = std::chrono::high_resolution_clock::now();


    Image res = img;
    cudaMemcpy(res.p.data(), d_out, imgSize, cudaMemcpyDeviceToHost);

    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res,outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    cudaFree(d_in);
    cudaFree(d_out);
    if (!thresholds.empty()) cudaFree(d_thresholds);

    auto tInput  = std::chrono::duration<double, std::milli>(t1-t0).count();
    auto tInit   = std::chrono::duration<double, std::milli>(tb-t1).count();
    auto tProc   = std::chrono::duration<double, std::milli>(ta-tb).count();
    auto tOutput = std::chrono::duration<double, std::milli>(t3-t2).count();

    std::cout << "================ Sobel Edge Detection ================\n";
    std::cout << "Program Type : CUDA\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Input      : " << tInput  << "\n";
    std::cout << "  Initialization : " << tInit << "\n";
    std::cout << "  Processing : " << tProc   << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";

}

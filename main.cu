
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <string>
#include <cstdlib>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "D:/Prog_THU_92/std_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "D:/Prog_THU_92/std_image_write.h"

constexpr int RUNS = 10;

#define CUDA_CHECK(call)                                           \
    do                                                             \
    {                                                              \
        cudaError_t err = (call);                                  \
        if (err != cudaSuccess)                                    \
        {                                                          \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                      << " (line " << __LINE__ << ")\n";           \
            std::exit(1);                                          \
        }                                                          \
    } while (0)

// Последовательная обработка на CPU
std::vector<unsigned char> sobelSingle(const unsigned char *image, int width, int height)
{
    int pixels = width * height;
    std::vector<float> intensity(pixels);
    std::vector<float> gradient(pixels, 0.0f);

    for (int i = 0; i < pixels; i++)
    {
        int p = i * 3;
        intensity[i] = (float(image[p]) + float(image[p + 1]) + float(image[p + 2])) / 3.0f;
    }

    for (int y = 1; y < height - 1; y++)
    {
        for (int x = 1; x < width - 1; x++)
        {
            float p00 = intensity[(y - 1) * width + x - 1];
            float p01 = intensity[(y - 1) * width + x];
            float p02 = intensity[(y - 1) * width + x + 1];

            float p10 = intensity[y * width + x - 1];
            float p12 = intensity[y * width + x + 1];

            float p20 = intensity[(y + 1) * width + x - 1];
            float p21 = intensity[(y + 1) * width + x];
            float p22 = intensity[(y + 1) * width + x + 1];

            float MX = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;

            float MY = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

            gradient[y * width + x] = std::sqrt(MX * MX + MY * MY);
        }
    }

    float maxGradient = 0.0f;

    for (int i = 0; i < pixels; i++)
    {
        if (gradient[i] > maxGradient)
            maxGradient = gradient[i];
    }

    std::vector<unsigned char> result(pixels, 0);

    if (maxGradient > 0.0f)
    {
        for (int i = 0; i < pixels; i++)
        {
            float value = gradient[i] * 255.0f / maxGradient;

            if (value > 255.0f)
                value = 255.0f;

            result[i] = static_cast<unsigned char>(value);
        }
    }

    return result;
}

// CUDA: перевод изображения в оттенки серого
__global__ void grayCUDA(const unsigned char *image, float *intensity, int pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < pixels)
    {
        int p = i * 3;

        intensity[i] = (float(image[p]) + float(image[p + 1]) + float(image[p + 2])) / 3.0f;
    }
}

// CUDA: вычисление градиента
__global__ void gradientCUDA(const float *intensity, float *gradient, int *maxBits, int width, int height)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= width * height)
        return;

    int x = i % width;
    int y = i / width;

    if (x == 0 || y == 0 ||
        x == width - 1 || y == height - 1)
    {
        gradient[i] = 0.0f;
        return;
    }

    float p00 = intensity[(y - 1) * width + x - 1];
    float p01 = intensity[(y - 1) * width + x];
    float p02 = intensity[(y - 1) * width + x + 1];

    float p10 = intensity[y * width + x - 1];
    float p12 = intensity[y * width + x + 1];

    float p20 = intensity[(y + 1) * width + x - 1];
    float p21 = intensity[(y + 1) * width + x];
    float p22 = intensity[(y + 1) * width + x + 1];

    float MX = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;

    float MY = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;

    float MR = sqrtf(MX * MX + MY * MY);

    gradient[i] = MR;

    atomicMax(maxBits, __float_as_int(MR));
}

// CUDA: нормирование градиента
__global__ void normalizeCUDA(const float *gradient, const int *maxBits, unsigned char *result, int pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= pixels)
        return;

    float maximum = __int_as_float(*maxBits);

    if (maximum > 0.0f)
    {
        float value = gradient[i] * 255.0f / maximum;
        result[i] = static_cast<unsigned char>(fminf(value, 255.0f));
    }
    else
    {
        result[i] = 0;
    }
}

// Запуск обработки на GPU
std::vector<unsigned char> sobelCUDA(const unsigned char *image, int width, int height)
{
    int pixels = width * height;

    size_t bytesRGB = size_t(pixels) * 3;
    size_t bytesFloat = size_t(pixels) * sizeof(float);

    unsigned char *d_image = nullptr;
    unsigned char *d_result = nullptr;
    float *d_intensity = nullptr;
    float *d_gradient = nullptr;
    int *d_maxBits = nullptr;

    CUDA_CHECK(cudaMalloc((void **)&d_image, bytesRGB));
    CUDA_CHECK(cudaMalloc((void **)&d_result, pixels));
    CUDA_CHECK(cudaMalloc((void **)&d_intensity, bytesFloat));
    CUDA_CHECK(cudaMalloc((void **)&d_gradient, bytesFloat));
    CUDA_CHECK(cudaMalloc((void **)&d_maxBits, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_image, image, bytesRGB, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_maxBits, 0, sizeof(int)));

    int threads = 256;
    int blocks = (pixels + threads - 1) / threads;

    grayCUDA<<<blocks, threads>>>(d_image, d_intensity, pixels);

    CUDA_CHECK(cudaGetLastError());

    gradientCUDA<<<blocks, threads>>>(d_intensity, d_gradient, d_maxBits, width, height);

    CUDA_CHECK(cudaGetLastError());

    normalizeCUDA<<<blocks, threads>>>(d_gradient, d_maxBits, d_result, pixels);

    CUDA_CHECK(cudaGetLastError());

    std::vector<unsigned char> result(pixels);

    CUDA_CHECK(cudaMemcpy(result.data(), d_result, pixels, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_image));
    CUDA_CHECK(cudaFree(d_result));
    CUDA_CHECK(cudaFree(d_intensity));
    CUDA_CHECK(cudaFree(d_gradient));
    CUDA_CHECK(cudaFree(d_maxBits));

    return result;
}

// Проверка времени и результатов
void testImage(const std::string &filename)
{
    int width = 0;
    int height = 0;
    int channels = 0;

    unsigned char *image = stbi_load(filename.c_str(), &width, &height, &channels, 3);

    if (image == nullptr)
    {
        std::cout << "Cannot open image: " << filename << "\n";
        return;
    }

    std::cout << "\nImage: " << filename << "\n";
    std::cout << "Size: " << width << "x" << height << "\n";

    std::vector<unsigned char> cpuResult;
    std::vector<unsigned char> gpuResult;

    double cpuTotal = 0.0;
    double gpuTotal = 0.0;

    std::cout << "\nCPU:\n";

    for (int run = 0; run < RUNS; run++)
    {
        auto start = std::chrono::steady_clock::now();

        cpuResult = sobelSingle(image, width, height);

        double time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        cpuTotal += time;

        std::cout << "Run " << run + 1 << ": " << std::fixed << std::setprecision(6) << time << " sec\n";
    }

    // Пробный запуск GPU
    sobelCUDA(image, width, height);

    std::cout << "\nCUDA GPU:\n";

    for (int run = 0; run < RUNS; run++)
    {
        auto start = std::chrono::steady_clock::now();

        gpuResult = sobelCUDA(image, width, height);

        double time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        gpuTotal += time;

        std::cout << "Run " << run + 1 << ": " << std::fixed << std::setprecision(6) << time << " sec\n";
    }

    double cpuAvg = cpuTotal / RUNS;
    double gpuAvg = gpuTotal / RUNS;

    int maxDiff = 0;
    int different = 0;

    for (size_t i = 0; i < cpuResult.size(); i++)
    {
        int diff = std::abs(int(cpuResult[i]) - int(gpuResult[i]));

        if (diff > 0)
            different++;

        if (diff > maxDiff)
            maxDiff = diff;
    }

    std::cout << "\nRESULTS\n";

    std::cout << "CPU average: " << cpuAvg << " sec\n";
    std::cout << "CUDA average: " << gpuAvg << " sec\n";

    if (gpuAvg > 0.0)
    {
        std::cout << "Acceleration: " << cpuAvg / gpuAvg << "x\n";
    }

    std::cout << "Exactly equal: " << (different == 0 ? "YES" : "NO") << "\n";

    std::cout << "Different pixels: " << different << "\n";
    std::cout << "Maximum pixel difference: " << maxDiff << "\n";

    std::string suffix = "_" + std::to_string(width) + "x" + std::to_string(height) + ".png";

    stbi_write_png(("result_cpu" + suffix).c_str(), width, height, 1, cpuResult.data(), width);
    stbi_write_png(("result_cuda" + suffix).c_str(), width, height, 1, gpuResult.data(), width);
    stbi_image_free(image);
}

int main(int argc, char *argv[])
{
    cudaDeviceProp prop;

    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "WWW" << "\n";
    std::vector<std::string> files_name = {"D:/Prog_THU_92/cs_3.jpg", "D:/Prog_THU_92/cs_2.jpg", "D:/Prog_THU_92/cs_11.jpg"};
    if (argc == 1)
    {
        for (int i = 0; i < files_name.size(); i++)
        {
            testImage(files_name[i]);
        }
    }
    else
    {
        for (int i = 1; i < argc; i++)
        {
            testImage(argv[i]);
        }
    }

    return 0;
}

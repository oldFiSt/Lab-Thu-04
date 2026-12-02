
#include <iostream>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cuda_runtime.h>

const int N = 4096;
const int RUNS = 10;

#define CUDA_CHECK(call)                                     \
	do                                                         \
	{                                                          \
		cudaError_t err = (call);                                \
		if (err != cudaSuccess)                                  \
		{                                                        \
			std::cerr << "CUDA error: " << cudaGetErrorString(err) \
								<< std::endl;                                \
			std::exit(1);                                          \
		}                                                        \
	} while (0)

// Последовательное умножение матриц на CPU
void mut_one(const std::vector<double> &A, const std::vector<double> &B, std::vector<double> &C)
{
	for (int i = 0; i < N; i++)
	{
		for (int j = 0; j < N; j++)
		{
			double sum = 0.0;

			for (int k = 0; k < N; k++)
			{
				sum += A[i * N + k] * B[k * N + j];
			}

			C[i * N + j] = sum;
		}
	}
}

// Умножение матриц на GPU
__global__ void mut_CUDA(const double *A, const double *B, double *C, int n)
{
	int i = blockIdx.y * blockDim.y + threadIdx.y;
	int j = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n && j < n)
	{
		double sum = 0.0;

		for (int k = 0; k < n; k++)
		{
			sum += A[i * n + k] * B[k * n + j];
		}

		C[i * n + j] = sum;
	}
}

// Подготовка данных и запуск CUDA
void run_CUDA(const std::vector<double> &A, const std::vector<double> &B, std::vector<double> &C)
{
	size_t bytes = N * N * sizeof(double);

	double *d_A = nullptr;
	double *d_B = nullptr;
	double *d_C = nullptr;

	// Выделение памяти на видеокарте
	CUDA_CHECK(cudaMalloc((void **)&d_A, bytes));
	CUDA_CHECK(cudaMalloc((void **)&d_B, bytes));
	CUDA_CHECK(cudaMalloc((void **)&d_C, bytes));

	// Передача матриц с CPU на GPU
	CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

	dim3 threads(16, 16);

	dim3 blocks((N + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

	mut_CUDA<<<blocks, threads>>>(d_A, d_B, d_C, N);

	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

	CUDA_CHECK(cudaFree(d_A));
	CUDA_CHECK(cudaFree(d_B));
	CUDA_CHECK(cudaFree(d_C));
}

int main()
{
	std::vector<double> A(N * N);
	std::vector<double> B(N * N);

	std::vector<double> C_one(N * N);
	std::vector<double> C_cuda(N * N);

	std::srand(12345);

	for (int i = 0; i < N * N; i++)
	{
		A[i] = (std::rand() % 101) / 10.0;
		B[i] = (std::rand() % 101) / 10.0;
	}

	cudaDeviceProp prop;

	CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

	std::cout << "GPU: " << prop.name << std::endl;
	std::cout << "Matrix size: " << N << " x " << N << std::endl;

	double total_one = 0.0;
	double total_cuda = 0.0;

	run_CUDA(A, B, C_cuda);

	bool correct = true;

	for (int run = 0; run < RUNS; run++)
	{
		std::cout << "\nRun " << run + 1 << std::endl;

		auto start_one = std::chrono::steady_clock::now();

		mut_one(A, B, C_one);

		double time_one = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_one).count();

		total_one += time_one;

		std::cout << "Time CPU: " << std::fixed << std::setprecision(6) << time_one << " sec" << std::endl;

		// Умножение на GPU
		auto start_cuda = std::chrono::steady_clock::now();

		run_CUDA(A, B, C_cuda);

		double time_cuda = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_cuda).count();

		total_cuda += time_cuda;

		std::cout << "Time CUDA: " << time_cuda << " sec" << std::endl;

		// Проверка правильности вычислений
		for (int i = 0; i < N * N; i++)
		{
			if (std::abs(C_one[i] - C_cuda[i]) > 0.000001)
			{
				correct = false;
				break;
			}
		}
	}

	double average_one = total_one / RUNS;
	double average_cuda = total_cuda / RUNS;

	std::cout << "\nRESULTS" << std::endl;

	std::cout << "CPU average: " << average_one << " sec" << std::endl;

	std::cout << "CUDA average: " << average_cuda << " sec" << std::endl;

	std::cout << "Acceleration: " << average_one / average_cuda << "x" << std::endl;

	if (correct)
	{
		std::cout << "Matrices are equal!" << std::endl;
	}
	else
	{
		std::cout << "Matrices are NOT equal!" << std::endl;
	}

	return 0;
}

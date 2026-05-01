#include <cuda_runtime.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

constexpr int M = 1024;
constexpr int N = 1024;
constexpr int T = 16;

__global__ void naive_transpose(const float* a, float* b, int m, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        b[col * m + row] = a[row * n + col];
    }
}

__global__ void tiled_transpose(const float* a, float* b, int m, int n) {
    __shared__ float tile[T][T + 1];

    int col = blockIdx.x * T + threadIdx.x;
    int row = blockIdx.y * T + threadIdx.y;

    if (row < m && col < n) {
        tile[threadIdx.y][threadIdx.x] = a[row * n + col];
    }

    __syncthreads();

    int out_col = blockIdx.y * T + threadIdx.x;
    int out_row = blockIdx.x * T + threadIdx.y;

    if (out_row < n && out_col < m) {
        b[out_row * m + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

int main() {
    std::vector<float> h_a(M * N);
    std::vector<float> h_b_naive(M * N, 0.0f);
    std::vector<float> h_b_tiled(M * N, 0.0f);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            h_a[i * N + j] = static_cast<float>(i * N + j);
        }
    }

    float* d_a = nullptr;
    float* d_b_naive = nullptr;
    float* d_b_tiled = nullptr;

    if (cudaMalloc(&d_a, h_a.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_naive, h_b_naive.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_tiled, h_b_tiled.size() * sizeof(float)) != cudaSuccess) {
        std::cerr << "cudaMalloc failed\n";
        return 1;
    }

    if (cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::cerr << "cudaMemcpy H2D failed\n";
        cudaFree(d_a);
        cudaFree(d_b_naive);
        cudaFree(d_b_tiled);
        return 1;
    }

    dim3 block(T, T);
    dim3 grid((N + T - 1) / T, (M + T - 1) / T);

    cudaEvent_t start_naive;
    cudaEvent_t stop_naive;
    cudaEvent_t start_tiled;
    cudaEvent_t stop_tiled;
    cudaEventCreate(&start_naive);
    cudaEventCreate(&stop_naive);
    cudaEventCreate(&start_tiled);
    cudaEventCreate(&stop_tiled);

    cudaEventRecord(start_naive);
    naive_transpose<<<grid, block>>>(d_a, d_b_naive, M, N);
    cudaEventRecord(stop_naive);
    cudaEventSynchronize(stop_naive);

    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "naive kernel launch failed\n";
        cudaFree(d_a);
        cudaFree(d_b_naive);
        cudaFree(d_b_tiled);
        cudaEventDestroy(start_naive);
        cudaEventDestroy(stop_naive);
        cudaEventDestroy(start_tiled);
        cudaEventDestroy(stop_tiled);
        return 1;
    }

    cudaEventRecord(start_tiled);
    tiled_transpose<<<grid, block>>>(d_a, d_b_tiled, M, N);
    cudaEventRecord(stop_tiled);
    cudaEventSynchronize(stop_tiled);

    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "tiled kernel launch failed\n";
        cudaFree(d_a);
        cudaFree(d_b_naive);
        cudaFree(d_b_tiled);
        cudaEventDestroy(start_naive);
        cudaEventDestroy(stop_naive);
        cudaEventDestroy(start_tiled);
        cudaEventDestroy(stop_tiled);
        return 1;
    }

    float naive_ms = 0.0f;
    float tiled_ms = 0.0f;
    cudaEventElapsedTime(&naive_ms, start_naive, stop_naive);
    cudaEventElapsedTime(&tiled_ms, start_tiled, stop_tiled);

    if (cudaMemcpy(h_b_naive.data(), d_b_naive, h_b_naive.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_b_tiled.data(), d_b_tiled, h_b_tiled.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::cerr << "cudaMemcpy D2H failed\n";
        cudaFree(d_a);
        cudaFree(d_b_naive);
        cudaFree(d_b_tiled);
        cudaEventDestroy(start_naive);
        cudaEventDestroy(stop_naive);
        cudaEventDestroy(start_tiled);
        cudaEventDestroy(stop_tiled);
        return 1;
    }

    bool ok_naive = true;
    bool ok_tiled = true;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float expected = h_a[i * N + j];
            if (std::fabs(h_b_naive[j * M + i] - expected) > 1.0e-5f) {
                ok_naive = false;
            }
            if (std::fabs(h_b_tiled[j * M + i] - expected) > 1.0e-5f) {
                ok_tiled = false;
            }
        }
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "naive_ms = " << naive_ms << '\n';
    std::cout << "tiled_ms = " << tiled_ms << '\n';
    std::cout << "naive_verification = " << (ok_naive ? "PASS" : "FAIL") << '\n';
    std::cout << "tiled_verification = " << (ok_tiled ? "PASS" : "FAIL") << '\n';

    cudaFree(d_a);
    cudaFree(d_b_naive);
    cudaFree(d_b_tiled);
    cudaEventDestroy(start_naive);
    cudaEventDestroy(stop_naive);
    cudaEventDestroy(start_tiled);
    cudaEventDestroy(stop_tiled);

    return (ok_naive && ok_tiled) ? 0 : 1;
}

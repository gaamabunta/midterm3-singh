#include <cuda_runtime.h>

#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

constexpr int M = 1024;
constexpr int N = 1024;
constexpr int TILE = 16;

static void check_cuda(cudaError_t code, const char* what) {
    if (code != cudaSuccess) {
        std::cerr << what << ": " << cudaGetErrorString(code) << '\n';
        std::exit(1);
    }
}

__global__ void naive_transpose_kernel(const float* input, float* output, int rows, int cols) {
    // Map this thread to one matrix element in the original matrix.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Guard against out-of-bounds accesses in the edge tiles.
    if (row < rows && col < cols) {
        // Store B[col][row] = A[row][col] using flat row-major indexing.
        output[col * rows + row] = input[row * cols + col];
    }
}

__global__ void tiled_transpose_kernel(const float* input, float* output, int rows, int cols) {
    // Shared-memory tile with +1 padding to break bank-conflict patterns
    // during the transposed access.
    __shared__ float tile[TILE][TILE + 1];

    int in_col = blockIdx.x * TILE + threadIdx.x;
    int in_row = blockIdx.y * TILE + threadIdx.y;

    // Phase 1: cooperatively load one tile from global memory.
    // Neighboring threads read neighboring addresses, which is coalesced.
    if (in_row < rows && in_col < cols) {
        tile[threadIdx.y][threadIdx.x] = input[in_row * cols + in_col];
    }

    // Ensure the whole tile is visible before any thread starts reading it transposed.
    __syncthreads();

    int out_col = blockIdx.y * TILE + threadIdx.x;
    int out_row = blockIdx.x * TILE + threadIdx.y;

    // Phase 2: write the tile back transposed.
    // Again, neighboring threads write neighboring global addresses.
    if (out_row < cols && out_col < rows) {
        output[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

static void fill_input(std::vector<float>& a) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            a[i * N + j] = static_cast<float>(i * N + j);
        }
    }
}

static bool verify_transpose(const std::vector<float>& original, const std::vector<float>& transposed) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float expected = original[i * N + j];
            float actual = transposed[j * M + i];
            if (std::fabs(actual - expected) > 1.0e-5f) {
                return false;
            }
        }
    }
    return true;
}

static float time_kernel(void (*launcher)(const float*, float*, dim3, dim3), const float* d_input, float* d_output,
                         dim3 grid, dim3 block) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
    launcher(d_input, d_output, grid, block);
    check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    check_cuda(cudaGetLastError(), "kernel launch");

    float elapsed_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    return elapsed_ms;
}

static void launch_naive(const float* d_input, float* d_output, dim3 grid, dim3 block) {
    naive_transpose_kernel<<<grid, block>>>(d_input, d_output, M, N);
}

static void launch_tiled(const float* d_input, float* d_output, dim3 grid, dim3 block) {
    tiled_transpose_kernel<<<grid, block>>>(d_input, d_output, M, N);
}

int main() {
    std::vector<float> h_input(M * N);
    std::vector<float> h_naive(M * N, 0.0f);
    std::vector<float> h_tiled(M * N, 0.0f);

    fill_input(h_input);

    float* d_input = nullptr;
    float* d_naive = nullptr;
    float* d_tiled = nullptr;

    check_cuda(cudaMalloc(&d_input, h_input.size() * sizeof(float)), "cudaMalloc(d_input)");
    check_cuda(cudaMalloc(&d_naive, h_naive.size() * sizeof(float)), "cudaMalloc(d_naive)");
    check_cuda(cudaMalloc(&d_tiled, h_tiled.size() * sizeof(float)), "cudaMalloc(d_tiled)");

    check_cuda(cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    // Time the baseline transpose with direct global-memory reads/writes.
    float naive_ms = time_kernel(launch_naive, d_input, d_naive, grid, block);

    // Time the tiled version that uses shared memory and the TILE x (TILE+1) padding trick.
    float tiled_ms = time_kernel(launch_tiled, d_input, d_tiled, grid, block);

    check_cuda(cudaMemcpy(h_naive.data(), d_naive, h_naive.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "cudaMemcpy naive D2H");
    check_cuda(cudaMemcpy(h_tiled.data(), d_tiled, h_tiled.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "cudaMemcpy tiled D2H");

    bool naive_ok = verify_transpose(h_input, h_naive);
    bool tiled_ok = verify_transpose(h_input, h_tiled);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "CUDA matrix transpose benchmark\n";
    std::cout << "matrix = " << M << " x " << N << '\n';
    std::cout << "tile = " << TILE << '\n';
    std::cout << "naive_ms = " << naive_ms << '\n';
    std::cout << "tiled_ms = " << tiled_ms << '\n';
    std::cout << "naive_verification = " << (naive_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "tiled_verification = " << (tiled_ok ? "PASS" : "FAIL") << '\n';

    check_cuda(cudaFree(d_input), "cudaFree(d_input)");
    check_cuda(cudaFree(d_naive), "cudaFree(d_naive)");
    check_cuda(cudaFree(d_tiled), "cudaFree(d_tiled)");

    return (naive_ok && tiled_ok) ? 0 : 1;
}

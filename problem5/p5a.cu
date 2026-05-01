#include <mpi.h>
#include <cuda_runtime.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

constexpr int M = 4096;
constexpr int N = 256;

__global__ void add_b_to_rows(double* a, const double* b, int rows, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < n) {
        a[row * n + col] += b[col];
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (M % size != 0) {
        if (rank == 0) {
            std::cerr << "Number of ranks must divide M = " << M << '\n';
        }
        MPI_Finalize();
        return 1;
    }

    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0) {
        if (rank == 0) {
            std::cerr << "No CUDA devices available\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (cudaSetDevice(rank % num_gpus) != cudaSuccess) {
        if (rank == 0) {
            std::cerr << "cudaSetDevice failed\n";
        }
        MPI_Finalize();
        return 1;
    }

    int rows_per_rank = M / size;
    std::vector<double> A;
    std::vector<double> B(N);
    std::vector<double> localA(rows_per_rank * N);

    if (rank == 0) {
        A.resize(M * N);
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                A[i * N + j] = static_cast<double>(i * N + j);
            }
        }
        for (int j = 0; j < N; ++j) {
            B[j] = static_cast<double>(j);
        }
    }

    MPI_Scatter(rank == 0 ? A.data() : nullptr, rows_per_rank * N, MPI_DOUBLE,
                localA.data(), rows_per_rank * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Bcast(B.data(), N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* dA = nullptr;
    double* dB = nullptr;

    if (cudaMalloc(&dA, localA.size() * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&dB, B.size() * sizeof(double)) != cudaSuccess) {
        if (rank == 0) {
            std::cerr << "cudaMalloc failed\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (cudaMemcpy(dA, localA.data(), localA.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dB, B.data(), B.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (rank == 0) {
            std::cerr << "cudaMemcpy H2D failed\n";
        }
        cudaFree(dA);
        cudaFree(dB);
        MPI_Finalize();
        return 1;
    }

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (rows_per_rank + block.y - 1) / block.y);
    add_b_to_rows<<<grid, block>>>(dA, dB, rows_per_rank, N);

    if (cudaDeviceSynchronize() != cudaSuccess) {
        if (rank == 0) {
            std::cerr << "kernel failed\n";
        }
        cudaFree(dA);
        cudaFree(dB);
        MPI_Finalize();
        return 1;
    }

    if (cudaMemcpy(localA.data(), dA, localA.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        if (rank == 0) {
            std::cerr << "cudaMemcpy D2H failed\n";
        }
        cudaFree(dA);
        cudaFree(dB);
        MPI_Finalize();
        return 1;
    }

    MPI_Gather(localA.data(), rows_per_rank * N, MPI_DOUBLE,
               rank == 0 ? A.data() : nullptr, rows_per_rank * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int ok = 1;
    if (rank == 0) {
        bool good = true;
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                double expected = static_cast<double>(i * N + 2 * j);
                if (std::fabs(A[i * N + j] - expected) > 1.0e-9) {
                    good = false;
                }
            }
        }

        std::cout << std::fixed << std::setprecision(1);
        std::cout << "verification = " << (good ? "PASS" : "FAIL") << '\n';
        std::cout << "matrix = " << M << " x " << N << '\n';
        std::cout << "ranks = " << size << '\n';
        std::cout << "gpus_seen = " << num_gpus << '\n';
        ok = good ? 1 : 0;
    }

    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);

    cudaFree(dA);
    cudaFree(dB);
    MPI_Finalize();
    return ok ? 0 : 1;
}

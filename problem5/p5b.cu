#include <mpi.h>
#include <cuda_runtime.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

constexpr int M = 4096;
constexpr int N = 256;

static void check_cuda(cudaError_t code, const char* what, int rank) {
    if (code != cudaSuccess) {
        std::cerr << "Rank " << rank << " " << what << ": " << cudaGetErrorString(code) << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

__global__ void add_vector_to_rows_kernel(double* local_a, const double* b, int local_rows, int n) {
    // Each thread is responsible for one matrix element in the local row block.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Flat indexing matches the assignment requirement directly.
    if (row < local_rows && col < n) {
        local_a[row * n + col] += b[col];
    }
}

static bool verify_result(const std::vector<double>& a) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double expected = static_cast<double>(i * N + 2 * j);
            if (std::fabs(a[i * N + j] - expected) > 1.0e-9) {
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (M % size != 0) {
        if (rank == 0) {
            std::cerr << "This program expects the number of MPI ranks to divide M = " << M << ".\n";
        }
        MPI_Finalize();
        return 1;
    }

    int num_gpus = 0;
    check_cuda(cudaGetDeviceCount(&num_gpus), "cudaGetDeviceCount", rank);
    if (num_gpus <= 0) {
        if (rank == 0) {
            std::cerr << "No CUDA devices were reported.\n";
        }
        MPI_Finalize();
        return 1;
    }

    // The assignment explicitly asks for cudaSetDevice(rank % numGPUs).
    check_cuda(cudaSetDevice(rank % num_gpus), "cudaSetDevice", rank);

    int rows_per_rank = M / size;
    std::vector<double> full_a;
    std::vector<double> b(N, 0.0);
    std::vector<double> local_a(rows_per_rank * N, 0.0);

    if (rank == 0) {
        full_a.resize(M * N);

        // Rank 0 creates the full matrix A with A[i][j] = i * N + j.
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                full_a[i * N + j] = static_cast<double>(i * N + j);
            }
        }

        // Rank 0 also creates the full vector B with B[j] = j.
        for (int j = 0; j < N; ++j) {
            b[j] = static_cast<double>(j);
        }
    }

    // Scatter contiguous row blocks of A.
    MPI_Scatter(rank == 0 ? full_a.data() : nullptr, rows_per_rank * N, MPI_DOUBLE,
                local_a.data(), rows_per_rank * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Broadcast the full vector B to every rank.
    MPI_Bcast(b.data(), N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* d_local_a = nullptr;
    double* d_b = nullptr;

    check_cuda(cudaMalloc(&d_local_a, local_a.size() * sizeof(double)), "cudaMalloc(d_local_a)", rank);
    check_cuda(cudaMalloc(&d_b, b.size() * sizeof(double)), "cudaMalloc(d_b)", rank);

    // Copy the scattered row chunk and the shared vector B to the selected GPU.
    check_cuda(cudaMemcpy(d_local_a, local_a.data(), local_a.size() * sizeof(double), cudaMemcpyHostToDevice),
               "cudaMemcpy local_a H2D", rank);
    check_cuda(cudaMemcpy(d_b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice),
               "cudaMemcpy b H2D", rank);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (rows_per_rank + block.y - 1) / block.y);

    // Launch the row-wise update: A[row][col] += B[col].
    add_vector_to_rows_kernel<<<grid, block>>>(d_local_a, d_b, rows_per_rank, N);
    check_cuda(cudaGetLastError(), "kernel launch", rank);

    // This synchronization point is required before the device-to-host copy.
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", rank);

    // Bring the updated local rows back to host memory before MPI_Gather.
    check_cuda(cudaMemcpy(local_a.data(), d_local_a, local_a.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "cudaMemcpy local_a D2H", rank);

    // Gather all updated row chunks back to rank 0.
    MPI_Gather(local_a.data(), rows_per_rank * N, MPI_DOUBLE,
               rank == 0 ? full_a.data() : nullptr, rows_per_rank * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int ok_flag = 1;
    if (rank == 0) {
        bool ok = verify_result(full_a);

        std::cout << std::fixed << std::setprecision(1);
        std::cout << "MPI + CUDA row-wise distributed matrix update\n";
        std::cout << "matrix = " << M << " x " << N << '\n';
        std::cout << "ranks = " << size << '\n';
        std::cout << "gpus_seen = " << num_gpus << '\n';
        std::cout << "verification = " << (ok ? "PASS" : "FAIL") << '\n';
        ok_flag = ok ? 1 : 0;
    }

    // Share the final verification result so every rank exits consistently.
    MPI_Bcast(&ok_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);

    check_cuda(cudaFree(d_local_a), "cudaFree(d_local_a)", rank);
    check_cuda(cudaFree(d_b), "cudaFree(d_b)", rank);

    MPI_Finalize();
    return ok_flag ? 0 : 1;
}

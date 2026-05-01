#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

struct Range {
    long long begin;
    long long end;
};

static Range linear_range(long long n, int rank, int size) {
    Range r;
    r.begin = rank * n / size;
    r.end = (rank + 1) * n / size;
    return r;
}

static double tree_reduce_sum(double local_value, int rank, int size) {
    double running_sum = local_value;

    // Build the reduction manually.
    // At each stage, a process either receives from a partner and stays active,
    // or sends once to its parent and becomes inactive.
    for (int step = 1; step < size; step *= 2) {
        if (rank % (2 * step) == 0) {
            int source = rank + step;
            if (source < size) {
                double incoming = 0.0;
                MPI_Recv(&incoming, 1, MPI_DOUBLE, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                running_sum += incoming;
            }
        } else if (rank % (2 * step) == step) {
            int destination = rank - step;
            MPI_Send(&running_sum, 1, MPI_DOUBLE, destination, 0, MPI_COMM_WORLD);
            break;
        }
    }

    return running_sum;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long N = 1024;
    if (argc > 1) {
        N = std::atoll(argv[1]);
    }

    if (N < 0) {
        if (rank == 0) {
            std::cerr << "N must be nonnegative.\n";
        }
        MPI_Finalize();
        return 1;
    }

    Range r = linear_range(N, rank, size);
    long long local_count = r.end - r.begin;

    // The timed region covers:
    // 1. logical distribution (ownership calculation + local chunk setup),
    // 2. local dot product,
    // 3. manual point-to-point tree reduction.
    double t0 = MPI_Wtime();

    std::vector<double> u(local_count);
    std::vector<double> v(local_count);

    // Each rank initializes only its own linear chunk.
    // For global index g in 1..N:
    //   u[g-1] = g
    //   v[g-1] = 1/g
    // so every product is exactly 1 and the global dot product is N.
    for (long long i = 0; i < local_count; ++i) {
        long long global_index_1based = r.begin + i + 1;
        u[i] = static_cast<double>(global_index_1based);
        v[i] = 1.0 / static_cast<double>(global_index_1based);
    }

    double local_dot = 0.0;

    // Local compute phase: sum the products for just this rank's slice.
    for (long long i = 0; i < local_count; ++i) {
        local_dot += u[i] * v[i];
    }

    // Manual binary-tree reduction using only MPI_Send and MPI_Recv.
    double global_dot = tree_reduce_sum(local_dot, rank, size);

    double elapsed = MPI_Wtime() - t0;
    double worst_case_time = 0.0;

    // The assignment allows MPI_Reduce only for the timing max.
    MPI_Reduce(&elapsed, &worst_case_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double expected = static_cast<double>(N);
        bool ok = std::fabs(global_dot - expected) < 1.0e-9;

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "MPI dot product with manual tree reduction\n";
        std::cout << "N = " << N << ", P = " << size << '\n';
        std::cout << "dot = " << global_dot << '\n';
        std::cout << "expected = " << expected << '\n';
        std::cout << "max_time_seconds = " << worst_case_time << '\n';
        std::cout << "verification = " << (ok ? "PASS" : "FAIL") << '\n';
    }

    MPI_Finalize();
    return 0;
}

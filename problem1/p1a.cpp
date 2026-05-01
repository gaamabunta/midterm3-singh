#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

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
            std::cerr << "N must be nonnegative\n";
        }
        MPI_Finalize();
        return 1;
    }

    long long start = rank * N / size;
    long long end = (rank + 1) * N / size;
    long long local_n = end - start;

    double t0 = MPI_Wtime();

    std::vector<double> u(local_n);
    std::vector<double> v(local_n);

    for (long long i = 0; i < local_n; ++i) {
        long long g = start + i + 1;
        u[i] = static_cast<double>(g);
        v[i] = 1.0 / static_cast<double>(g);
    }

    double local_dot = 0.0;
    for (long long i = 0; i < local_n; ++i) {
        local_dot += u[i] * v[i];
    }

    double global_dot = local_dot;

    for (int step = 1; step < size; step *= 2) {
        if (rank % (2 * step) == 0) {
            int src = rank + step;
            if (src < size) {
                double x = 0.0;
                MPI_Recv(&x, 1, MPI_DOUBLE, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                global_dot += x;
            }
        } else if (rank % (2 * step) == step) {
            int dst = rank - step;
            MPI_Send(&global_dot, 1, MPI_DOUBLE, dst, 0, MPI_COMM_WORLD);
            break;
        }
    }

    double elapsed = MPI_Wtime() - t0;
    double max_elapsed = 0.0;

    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "N = " << N << ", P = " << size << '\n';
        std::cout << "dot = " << global_dot << '\n';
        std::cout << "expected = " << static_cast<double>(N) << '\n';
        std::cout << "max_time_seconds = " << max_elapsed << '\n';
        std::cout << "verification = "
                  << (std::fabs(global_dot - static_cast<double>(N)) < 1.0e-9 ? "PASS" : "FAIL")
                  << '\n';
    }

    MPI_Finalize();
    return 0;
}

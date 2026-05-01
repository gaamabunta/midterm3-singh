#include <Kokkos_Core.hpp>

#include <iomanip>
#include <iostream>
#include <limits>

static void initialize_input(Kokkos::View<double**>& A, int M, int N) {
    // Kokkos views may live in device memory, so initialize through a host mirror
    // and then deep-copy to the execution space.
    auto A_host = Kokkos::create_mirror_view(A);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            A_host(i, j) = (static_cast<double>(i) - 500.0) * (static_cast<double>(j) - 500.0);
        }
    }

    Kokkos::deep_copy(A, A_host);
}

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        const int M = 1000;
        const int N = 1000;

        Kokkos::View<double**> A("A", M, N);
        initialize_input(A, M, N);

        // MDRangePolicy<Rank<2>> gives the required 2D iteration space over (i, j).
        Kokkos::MDRangePolicy<Kokkos::Rank<2>> policy({0, 0}, {M, N});

        // Time just the update phase.
        Kokkos::Timer update_timer;
        Kokkos::parallel_for(
            "absolute_value_update", policy, KOKKOS_LAMBDA(const int i, const int j) {
                // The assignment asks us to replace every negative entry with its absolute value.
                if (A(i, j) < 0.0) {
                    A(i, j) = -A(i, j);
                }
            });

        // Fence before reading the timer so the update kernel is definitely finished.
        Kokkos::fence();
        double update_time = update_timer.seconds();

        double max_value = -std::numeric_limits<double>::infinity();
        double min_value = std::numeric_limits<double>::infinity();

        // Time the reduction phase as a separate region.
        // Using two reductions is the simplest clean way to compute both max and min.
        Kokkos::Timer reduce_timer;

        Kokkos::parallel_reduce(
            "max_reduce", policy,
            KOKKOS_LAMBDA(const int i, const int j, double& local_max) {
                if (A(i, j) > local_max) {
                    local_max = A(i, j);
                }
            },
            Kokkos::Max<double>(max_value));

        Kokkos::parallel_reduce(
            "min_reduce", policy,
            KOKKOS_LAMBDA(const int i, const int j, double& local_min) {
                if (A(i, j) < local_min) {
                    local_min = A(i, j);
                }
            },
            Kokkos::Min<double>(min_value));

        // Fence before consuming the reduction results on the host.
        Kokkos::fence();
        double reduce_time = reduce_timer.seconds();

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Kokkos 2D View update and reduction\n";
        std::cout << "shape = " << M << " x " << N << '\n';
        std::cout << "max = " << max_value << '\n';
        std::cout << "min = " << min_value << '\n';
        std::cout << "update_time_seconds = " << update_time << '\n';
        std::cout << "reduce_time_seconds = " << reduce_time << '\n';
    }
    Kokkos::finalize();
    return 0;
}

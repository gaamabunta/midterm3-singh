#include <Kokkos_Core.hpp>

#include <iomanip>
#include <iostream>
#include <limits>

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        const int M = 1000;
        const int N = 1000;

        Kokkos::View<double**> A("A", M, N);
        auto A_h = Kokkos::create_mirror_view(A);

        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                A_h(i, j) = (static_cast<double>(i) - 500.0) * (static_cast<double>(j) - 500.0);
            }
        }

        Kokkos::deep_copy(A, A_h);

        Kokkos::MDRangePolicy<Kokkos::Rank<2>> policy({0, 0}, {M, N});

        Kokkos::Timer update_timer;
        Kokkos::parallel_for(
            "abs_update", policy, KOKKOS_LAMBDA(const int i, const int j) {
                if (A(i, j) < 0.0) {
                    A(i, j) = -A(i, j);
                }
            });
        Kokkos::fence();
        double update_time = update_timer.seconds();

        double max_value = -std::numeric_limits<double>::infinity();
        double min_value = std::numeric_limits<double>::infinity();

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

        Kokkos::fence();
        double reduce_time = reduce_timer.seconds();

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "max = " << max_value << '\n';
        std::cout << "min = " << min_value << '\n';
        std::cout << "update_time_seconds = " << update_time << '\n';
        std::cout << "reduce_time_seconds = " << reduce_time << '\n';
    }
    Kokkos::finalize();
    return 0;
}

#include "csr_io.hpp"
#include "csr_spmv_kernels.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    const char* matrix = nullptr;
    const char* vector = nullptr;
    const char* mode = nullptr;
    int warmup = 5;
    int repeats = 15;
    int iterations = 10;
};

int positive_integer(const char* text, const char* name) {
    const int value = std::stoi(text);
    if (value <= 0) {
        throw std::runtime_error(std::string(name) + " must be positive");
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    if (argc < 4 || argc > 10) {
        throw std::runtime_error(
            "Usage: csr_benchmark <matrix> <vector> <serial|openmp> "
            "[--warmup N --repeats N --iterations N]");
    }
    Options options{argv[1], argv[2], argv[3]};
    int index = 4;
    while (index < argc) {
        if (index + 1 >= argc) {
            throw std::runtime_error("Missing numeric option value");
        }
        const std::string flag = argv[index];
        const int value = positive_integer(argv[index + 1], flag.c_str());
        if (flag == "--warmup") {
            options.warmup = value;
        } else if (flag == "--repeats") {
            options.repeats = value;
        } else if (flag == "--iterations") {
            options.iterations = value;
        } else {
            throw std::runtime_error("Unknown option: " + flag);
        }
        index += 2;
    }
    const std::string mode = options.mode;
    if (mode != "serial" && mode != "openmp") {
        throw std::runtime_error("Mode must be serial or openmp");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        const test_io::Matrix matrix = test_io::read_matrix(options.matrix);
        const std::vector<double> x = test_io::read_vector(options.vector, matrix.columns);
        std::vector<double> y(static_cast<std::size_t>(matrix.rows), 0.0);
        const bool use_openmp = std::string(options.mode) == "openmp";

        auto run_once = [&]() {
            if (use_openmp) {
                csr_spmv::spmv_openmp(
                    matrix.rows, matrix.row_ptr.data(), matrix.col_idx.data(),
                    matrix.values.data(), x.data(), y.data());
            } else {
                csr_spmv::spmv_serial(
                    matrix.rows, matrix.row_ptr.data(), matrix.col_idx.data(),
                    matrix.values.data(), x.data(), y.data());
            }
        };

        for (int index = 0; index < options.warmup; ++index) {
            run_once();
        }

        std::cout << "mode,omp_max_threads,rows,columns,nnz,warmup,iterations,repeat,"
                     "total_seconds,seconds_per_spmv,checksum\n";
        for (int repeat = 0; repeat < options.repeats; ++repeat) {
            // Only the kernel calls are inside the timed interval. Parsing,
            // allocation, warmup and checksum calculation are outside it.
            // omp_get_wtime uses the OpenMP runtime's high-resolution wall timer.
            // MinGW 8's steady_clock can be too coarse for a short kernel batch.
            const double start = omp_get_wtime();
            for (int iteration = 0; iteration < options.iterations; ++iteration) {
                run_once();
            }
            const double stop = omp_get_wtime();
            const double total_seconds = stop - start;
            if (!(total_seconds > 0.0)) {
                throw std::runtime_error("Non-positive timing interval; increase iterations");
            }
            double checksum = 0.0;
            for (const double value : y) {
                checksum += value;
            }
            std::cout << std::setprecision(17) << options.mode << ',' << omp_get_max_threads()
                      << ',' << matrix.rows << ',' << matrix.columns << ','
                      << matrix.values.size() << ',' << options.warmup << ','
                      << options.iterations << ',' << repeat << ',' << total_seconds << ','
                      << total_seconds / options.iterations << ',' << checksum << '\n';
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "benchmark driver error: " << error.what() << '\n';
        return 2;
    }
}

#include "csr_spmv_kernels.hpp"
#include "../bench/csr_io.hpp"

#include <algorithm>
#include <cmath>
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
    double abs_tol = 1e-10;
    double rel_tol = 1e-10;
};

Options parse_options(int argc, char** argv) {
    if (argc < 4 || argc > 8) {
        throw std::runtime_error(
            "Usage: csr_correctness <matrix> <vector> <serial|openmp> "
            "[--abs-tol value --rel-tol value]");
    }
    Options options{argv[1], argv[2], argv[3]};
    int index = 4;
    while (index < argc) {
        if (index + 1 >= argc) {
            throw std::runtime_error("Missing tolerance value");
        }
        const std::string flag = argv[index];
        const double value = std::stod(argv[index + 1]);
        if (flag == "--abs-tol") {
            options.abs_tol = value;
        } else if (flag == "--rel-tol") {
            options.rel_tol = value;
        } else {
            throw std::runtime_error("Unknown option: " + flag);
        }
        if (!(value >= 0.0) || !std::isfinite(value)) {
            throw std::runtime_error("Tolerances must be finite and non-negative");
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

        // Independent reference: consume coordinate entries directly and accumulate
        // in long double instead of traversing CSR with the kernel's double loop.
        std::vector<long double> reference(static_cast<std::size_t>(matrix.rows), 0.0L);
        for (const test_io::Entry& entry : matrix.entries) {
            reference[static_cast<std::size_t>(entry.row)] +=
                static_cast<long double>(entry.value) *
                static_cast<long double>(x[static_cast<std::size_t>(entry.column)]);
        }

        std::vector<double> actual(static_cast<std::size_t>(matrix.rows), 0.0);
        if (std::string(options.mode) == "serial") {
            csr_spmv::spmv_serial(
                matrix.rows, matrix.row_ptr.data(), matrix.col_idx.data(),
                matrix.values.data(), x.data(), actual.data());
        } else {
            csr_spmv::spmv_openmp(
                matrix.rows, matrix.row_ptr.data(), matrix.col_idx.data(),
                matrix.values.data(), x.data(), actual.data());
        }

        long double max_abs_error = 0.0L;
        long double max_rel_error = 0.0L;
        long double reference_checksum = 0.0L;
        int failed_rows = 0;
        for (int row = 0; row < matrix.rows; ++row) {
            const long double expected = reference[static_cast<std::size_t>(row)];
            const long double observed = actual[static_cast<std::size_t>(row)];
            const long double error = std::fabs(observed - expected);
            const long double relative =
                error / std::max(std::fabs(expected), 1e-300L);
            const long double allowed =
                static_cast<long double>(options.abs_tol) +
                static_cast<long double>(options.rel_tol) * std::fabs(expected);
            max_abs_error = std::max(max_abs_error, error);
            if (std::fabs(expected) > 0.0L) {
                max_rel_error = std::max(max_rel_error, relative);
            }
            if (!(error <= allowed)) {
                if (failed_rows < 10) {
                    std::cerr << "row=" << row << " expected=" << std::setprecision(18)
                              << static_cast<double>(expected) << " actual=" << observed
                              << " abs_error=" << static_cast<double>(error) << '\n';
                }
                ++failed_rows;
            }
            reference_checksum += expected;
        }

        std::cout << std::setprecision(17)
                  << "mode,omp_max_threads,rows,columns,nnz,abs_tol,rel_tol,"
                     "max_abs_error,max_rel_error,failed_rows,passed,reference_checksum\n"
                  << options.mode << ',' << omp_get_max_threads() << ',' << matrix.rows << ','
                  << matrix.columns << ',' << matrix.values.size() << ',' << options.abs_tol
                  << ',' << options.rel_tol << ',' << static_cast<double>(max_abs_error)
                  << ',' << static_cast<double>(max_rel_error) << ',' << failed_rows << ','
                  << (failed_rows == 0 ? "true" : "false") << ','
                  << static_cast<double>(reference_checksum) << '\n';
        return failed_rows == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "correctness driver error: " << error.what() << '\n';
        return 2;
    }
}

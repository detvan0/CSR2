#include "csr_spmv_kernels.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool read_vector(const char* filename, std::vector<double>& values) {
    FILE* file = std::fopen(filename, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "Cannot open vector file: %s\n", filename);
        return false;
    }

    int count = 0;
    if (std::fscanf(file, "%d", &count) != 1 || count < 0) {
        std::fprintf(stderr, "Invalid vector size in: %s\n", filename);
        std::fclose(file);
        return false;
    }

    values.resize(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        if (std::fscanf(file, "%lf", &values[static_cast<std::size_t>(index)]) != 1) {
            std::fprintf(stderr, "Invalid vector value in: %s\n", filename);
            std::fclose(file);
            return false;
        }
    }

    std::fclose(file);
    return true;
}

bool read_csr(
    const char* filename,
    int& row_count,
    int& column_count,
    std::vector<int>& row_ptr,
    std::vector<int>& col_idx,
    std::vector<double>& values) {
    FILE* file = std::fopen(filename, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "Cannot open matrix file: %s\n", filename);
        return false;
    }

    int declared_nnz = 0;
    if (std::fscanf(file, "%d %d %d", &row_count, &column_count, &declared_nnz) != 3 ||
        row_count < 0 || column_count < 0 || declared_nnz < 0) {
        std::fprintf(stderr, "Invalid matrix header in: %s\n", filename);
        std::fclose(file);
        return false;
    }

    row_ptr.assign(static_cast<std::size_t>(row_count) + 1, 0);
    col_idx.resize(static_cast<std::size_t>(declared_nnz));
    values.resize(static_cast<std::size_t>(declared_nnz));

    int last_row = -1;
    int actual_nnz = 0;

    for (int entry = 0; entry < declared_nnz; ++entry) {
        int column = 0;
        int row = 0;
        double value = 0.0;

        if (std::fscanf(file, "%d %d %lf", &column, &row, &value) != 3) {
            std::fprintf(stderr, "Invalid matrix entry in: %s\n", filename);
            std::fclose(file);
            return false;
        }

        --row;
        --column;
        if (row < 0 || row >= row_count || column < 0 || column >= column_count ||
            row < last_row) {
            std::fprintf(stderr, "Matrix entries must be in range and ordered by row.\n");
            std::fclose(file);
            return false;
        }

        while (last_row < row) {
            ++last_row;
            row_ptr[static_cast<std::size_t>(last_row)] = actual_nnz;
        }

        col_idx[static_cast<std::size_t>(actual_nnz)] = column;
        values[static_cast<std::size_t>(actual_nnz)] = value;
        ++actual_nnz;
    }

    while (last_row < row_count) {
        ++last_row;
        row_ptr[static_cast<std::size_t>(last_row)] = actual_nnz;
    }

    std::fclose(file);
    return actual_nnz == declared_nnz;
}

void print_usage(const char* program) {
    std::fprintf(
        stderr,
        "Usage: %s <matrix> <vector> [serial|openmp]\n",
        program);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    const bool use_openmp = argc == 4 && std::strcmp(argv[3], "openmp") == 0;
    if (argc == 4 && !use_openmp && std::strcmp(argv[3], "serial") != 0) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    int row_count = 0;
    int column_count = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> matrix_values;
    if (!read_csr(
            argv[1],
            row_count,
            column_count,
            row_ptr,
            col_idx,
            matrix_values)) {
        return EXIT_FAILURE;
    }

    std::vector<double> vector_values;
    if (!read_vector(argv[2], vector_values) ||
        vector_values.size() != static_cast<std::size_t>(column_count)) {
        std::fprintf(stderr, "Vector length must equal the matrix column count.\n");
        return EXIT_FAILURE;
    }

    std::vector<double> result(static_cast<std::size_t>(row_count));
    if (use_openmp) {
        csr_spmv::spmv_openmp(
            row_count,
            row_ptr.data(),
            col_idx.data(),
            matrix_values.data(),
            vector_values.data(),
            result.data());
    } else {
        csr_spmv::spmv_serial(
            row_count,
            row_ptr.data(),
            col_idx.data(),
            matrix_values.data(),
            vector_values.data(),
            result.data());
    }

    FILE* output = std::fopen("answer_serial.mtx", "wb");
    if (output == nullptr) {
        std::fprintf(stderr, "Cannot create output file: answer_serial.mtx\n");
        return EXIT_FAILURE;
    }

    std::fprintf(output, "%d\n", row_count);
    for (int row = 0; row < row_count; ++row) {
        std::fprintf(output, "%.6lf\n", result[static_cast<std::size_t>(row)]);
    }

    std::fclose(output);
    return EXIT_SUCCESS;
}

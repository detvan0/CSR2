#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace test_io {

struct Entry {
    int row;
    int column;
    double value;
};

struct Matrix {
    int rows = 0;
    int columns = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> values;
    std::vector<Entry> entries;
};

inline Matrix read_matrix(const char* filename) {
    FILE* file = std::fopen(filename, "rb");
    if (file == nullptr) {
        throw std::runtime_error(std::string("Cannot open matrix: ") + filename);
    }

    Matrix matrix;
    int declared_nnz = 0;
    if (std::fscanf(file, "%d %d %d", &matrix.rows, &matrix.columns, &declared_nnz) != 3 ||
        matrix.rows < 0 || matrix.columns < 0 || declared_nnz < 0) {
        std::fclose(file);
        throw std::runtime_error("Invalid matrix header");
    }

    matrix.row_ptr.assign(static_cast<std::size_t>(matrix.rows) + 1, 0);
    matrix.col_idx.reserve(static_cast<std::size_t>(declared_nnz));
    matrix.values.reserve(static_cast<std::size_t>(declared_nnz));
    matrix.entries.reserve(static_cast<std::size_t>(declared_nnz));

    int last_row = -1;
    for (int index = 0; index < declared_nnz; ++index) {
        int column = 0;
        int row = 0;
        double value = 0.0;
        if (std::fscanf(file, "%d %d %lf", &column, &row, &value) != 3) {
            std::fclose(file);
            throw std::runtime_error("Missing or invalid matrix entry");
        }
        --row;
        --column;
        if (row < 0 || row >= matrix.rows || column < 0 || column >= matrix.columns ||
            row < last_row) {
            std::fclose(file);
            throw std::runtime_error("Matrix entry is out of range or rows are not ordered");
        }
        while (last_row < row) {
            ++last_row;
            matrix.row_ptr[static_cast<std::size_t>(last_row)] =
                static_cast<int>(matrix.values.size());
        }
        matrix.col_idx.push_back(column);
        matrix.values.push_back(value);
        matrix.entries.push_back({row, column, value});
    }
    while (last_row < matrix.rows) {
        ++last_row;
        matrix.row_ptr[static_cast<std::size_t>(last_row)] =
            static_cast<int>(matrix.values.size());
    }

    int extra = 0;
    if (std::fscanf(file, "%d", &extra) == 1) {
        std::fclose(file);
        throw std::runtime_error("Matrix contains entries beyond its declared nnz");
    }
    std::fclose(file);
    return matrix;
}

inline std::vector<double> read_vector(const char* filename, int expected_size) {
    FILE* file = std::fopen(filename, "rb");
    if (file == nullptr) {
        throw std::runtime_error(std::string("Cannot open vector: ") + filename);
    }
    int count = 0;
    if (std::fscanf(file, "%d", &count) != 1 || count != expected_size) {
        std::fclose(file);
        throw std::runtime_error("Vector length does not match the matrix column count");
    }
    std::vector<double> values(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        if (std::fscanf(file, "%lf", &values[static_cast<std::size_t>(index)]) != 1) {
            std::fclose(file);
            throw std::runtime_error("Missing or invalid vector value");
        }
    }
    double extra = 0.0;
    if (std::fscanf(file, "%lf", &extra) == 1) {
        std::fclose(file);
        throw std::runtime_error("Vector contains values beyond its declared length");
    }
    std::fclose(file);
    return values;
}

}  // namespace test_io

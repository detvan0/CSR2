#include "csr_spmv_kernels.hpp"

namespace csr_spmv {

void spmv_serial(
    int row_count,
    const int* row_ptr,
    const int* col_idx,
    const double* values,
    const double* x,
    double* y) noexcept {
    for (int row = 0; row < row_count; ++row) {
        double sum = 0.0;

        for (int index = row_ptr[row]; index < row_ptr[row + 1]; ++index) {
            sum += values[index] * x[col_idx[index]];
        }

        y[row] = sum;
    }
}

void spmv_openmp(
    int row_count,
    const int* row_ptr,
    const int* col_idx,
    const double* values,
    const double* x,
    double* y) noexcept {
#pragma omp parallel for schedule(static)
    for (int row = 0; row < row_count; ++row) {
        double sum = 0.0;

        for (int index = row_ptr[row]; index < row_ptr[row + 1]; ++index) {
            sum += values[index] * x[col_idx[index]];
        }

        y[row] = sum;
    }
}

}  // namespace csr_spmv

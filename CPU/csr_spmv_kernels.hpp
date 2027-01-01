#pragma once

namespace csr_spmv {

// Computes y = A * x for a matrix stored in compressed sparse row format.
// row_ptr has row_count + 1 entries. col_idx and values have
// row_ptr[row_count] entries. x has column_count entries and y has
// row_count entries.
void spmv_serial(
    int row_count,
    const int* row_ptr,
    const int* col_idx,
    const double* values,
    const double* x,
    double* y) noexcept;

// Same operation as spmv_serial. Rows are distributed across OpenMP threads;
// the number of threads is controlled by the normal OpenMP runtime settings,
// such as OMP_NUM_THREADS.
void spmv_openmp(
    int row_count,
    const int* row_ptr,
    const int* col_idx,
    const double* values,
    const double* x,
    double* y) noexcept;

}  // namespace csr_spmv

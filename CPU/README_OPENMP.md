# OpenMP CSR SpMV

This directory now provides reusable serial and row-parallel OpenMP kernels
for double-precision CSR SpMV.

## Kernel interface

Include `csr_spmv_kernels.hpp` and link `csr_spmv_kernels.cpp`.

```cpp
csr_spmv::spmv_serial(
    row_count, row_ptr, col_idx, values, x, y);

csr_spmv::spmv_openmp(
    row_count, row_ptr, col_idx, values, x, y);
```

The OpenMP implementation assigns rows to threads with a static schedule.
Each row is accumulated in its original order, so the serial and OpenMP
versions use the same floating-point operation order per row.

## Build the command-line program

From the repository root with GCC:

```sh
g++ -std=c++17 -O3 -march=native -fopenmp \
    -Wall -Wextra -Wpedantic \
    CPU/CSR_SPMV.cpp CPU/csr_spmv_kernels.cpp \
    -o CSR_SPMV
```

On Windows, run the command from a shell whose `PATH` contains the MinGW
binary directory and its runtime libraries. An ASCII-only output path is
recommended.

## Run

```sh
./CSR_SPMV matrix.txt vector.txt serial
OMP_NUM_THREADS=4 ./CSR_SPMV matrix.txt vector.txt openmp
```

PowerShell equivalent:

```powershell
.\CSR_SPMV.exe matrix.txt vector.txt serial
$env:OMP_NUM_THREADS = '4'
.\CSR_SPMV.exe matrix.txt vector.txt openmp
```

If the final argument is omitted, the serial kernel is selected.

The matrix text format inherited from upstream is:

```text
<row_count> <column_count> <nnz>
<column> <row> <value>
...
```

Rows and columns are one-based, and entries must be ordered by row. The vector
file contains the element count followed by the vector values. The command
writes results to `answer_serial.mtx`.

The command-line program separates the matrix-vector computation from output
file generation. External process timing still includes input parsing and
output; kernel benchmarks should call the reusable functions directly.

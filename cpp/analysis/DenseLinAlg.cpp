#include "analysis/DenseLinAlg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace bng::analysis {

DenseMatrix DenseMatrix::identity(std::size_t n) {
    DenseMatrix m(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        m(i, i) = 1.0;
    }
    return m;
}

DenseMatrix DenseMatrix::transpose() const {
    DenseMatrix t(cols, rows, 0.0);
    if (rows == 0 || cols == 0) return t;
    const double* src = data.data();
    double* dst = t.data.data();
    constexpr std::size_t kTile = 32;
    if (rows <= 16 && cols <= 16) {
        for (std::size_t i = 0; i < rows; ++i) {
            const double* srow = src + i * cols;
            for (std::size_t j = 0; j < cols; ++j) {
                dst[j * rows + i] = srow[j];
            }
        }
        return t;
    }
    for (std::size_t ib = 0; ib < rows; ib += kTile) {
        const std::size_t iEnd = std::min(ib + kTile, rows);
        for (std::size_t jb = 0; jb < cols; jb += kTile) {
            const std::size_t jEnd = std::min(jb + kTile, cols);
            for (std::size_t i = ib; i < iEnd; ++i) {
                const double* srow = src + i * cols;
                for (std::size_t j = jb; j < jEnd; ++j) {
                    dst[j * rows + i] = srow[j];
                }
            }
        }
    }
    return t;
}

namespace {

// Register-resident 4x8 GEMM micro-kernel (2x k-unrolled for ARM64 NEON / x86 AVX2 ILP):
// C[0..3][0..7] += alpha * A[0..3][0..K-1] * Bpack[0..K-1][0..7]
inline void gemmKernel4x8(std::size_t K, double alpha,
                          const double* __restrict a0, const double* __restrict a1,
                          const double* __restrict a2, const double* __restrict a3,
                          const double* __restrict bp,
                          double* __restrict c0, double* __restrict c1,
                          double* __restrict c2, double* __restrict c3) {
    double r00 = 0, r01 = 0, r02 = 0, r03 = 0, r04 = 0, r05 = 0, r06 = 0, r07 = 0;
    double r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0, r17 = 0;
    double r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0, r25 = 0, r26 = 0, r27 = 0;
    double r30 = 0, r31 = 0, r32 = 0, r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0;
    for (std::size_t k = 0; k < K; ++k) {
        const double b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
        const double b4 = bp[4], b5 = bp[5], b6 = bp[6], b7 = bp[7];
        bp += 8;
        const double v0 = a0[k];
        r00 += v0 * b0; r01 += v0 * b1; r02 += v0 * b2; r03 += v0 * b3;
        r04 += v0 * b4; r05 += v0 * b5; r06 += v0 * b6; r07 += v0 * b7;
        const double v1 = a1[k];
        r10 += v1 * b0; r11 += v1 * b1; r12 += v1 * b2; r13 += v1 * b3;
        r14 += v1 * b4; r15 += v1 * b5; r16 += v1 * b6; r17 += v1 * b7;
        const double v2 = a2[k];
        r20 += v2 * b0; r21 += v2 * b1; r22 += v2 * b2; r23 += v2 * b3;
        r24 += v2 * b4; r25 += v2 * b5; r26 += v2 * b6; r27 += v2 * b7;
        const double v3 = a3[k];
        r30 += v3 * b0; r31 += v3 * b1; r32 += v3 * b2; r33 += v3 * b3;
        r34 += v3 * b4; r35 += v3 * b5; r36 += v3 * b6; r37 += v3 * b7;
    }
    c0[0] += alpha * r00; c0[1] += alpha * r01; c0[2] += alpha * r02; c0[3] += alpha * r03;
    c0[4] += alpha * r04; c0[5] += alpha * r05; c0[6] += alpha * r06; c0[7] += alpha * r07;
    c1[0] += alpha * r10; c1[1] += alpha * r11; c1[2] += alpha * r12; c1[3] += alpha * r13;
    c1[4] += alpha * r14; c1[5] += alpha * r15; c1[6] += alpha * r16; c1[7] += alpha * r17;
    c2[0] += alpha * r20; c2[1] += alpha * r21; c2[2] += alpha * r22; c2[3] += alpha * r23;
    c2[4] += alpha * r24; c2[5] += alpha * r25; c2[6] += alpha * r26; c2[7] += alpha * r27;
    c3[0] += alpha * r30; c3[1] += alpha * r31; c3[2] += alpha * r32; c3[3] += alpha * r33;
    c3[4] += alpha * r34; c3[5] += alpha * r35; c3[6] += alpha * r36; c3[7] += alpha * r37;
}

// Register-resident 4x4 tail micro-kernel for remaining 4-column blocks
inline void gemmKernel4x4(std::size_t K, double alpha,
                          const double* __restrict a0, const double* __restrict a1,
                          const double* __restrict a2, const double* __restrict a3,
                          const double* __restrict B, std::size_t ldB,
                          double* __restrict c0, double* __restrict c1,
                          double* __restrict c2, double* __restrict c3) {
    double r00 = 0, r01 = 0, r02 = 0, r03 = 0;
    double r10 = 0, r11 = 0, r12 = 0, r13 = 0;
    double r20 = 0, r21 = 0, r22 = 0, r23 = 0;
    double r30 = 0, r31 = 0, r32 = 0, r33 = 0;
    for (std::size_t k = 0; k < K; ++k) {
        const double* __restrict bk = B + k * ldB;
        const double b0 = bk[0], b1 = bk[1], b2 = bk[2], b3 = bk[3];
        const double v0 = a0[k];
        r00 += v0 * b0; r01 += v0 * b1; r02 += v0 * b2; r03 += v0 * b3;
        const double v1 = a1[k];
        r10 += v1 * b0; r11 += v1 * b1; r12 += v1 * b2; r13 += v1 * b3;
        const double v2 = a2[k];
        r20 += v2 * b0; r21 += v2 * b1; r22 += v2 * b2; r23 += v2 * b3;
        const double v3 = a3[k];
        r30 += v3 * b0; r31 += v3 * b1; r32 += v3 * b2; r33 += v3 * b3;
    }
    c0[0] += alpha * r00; c0[1] += alpha * r01; c0[2] += alpha * r02; c0[3] += alpha * r03;
    c1[0] += alpha * r10; c1[1] += alpha * r11; c1[2] += alpha * r12; c1[3] += alpha * r13;
    c2[0] += alpha * r20; c2[1] += alpha * r21; c2[2] += alpha * r22; c2[3] += alpha * r23;
    c3[0] += alpha * r30; c3[1] += alpha * r31; c3[2] += alpha * r32; c3[3] += alpha * r33;
}

// General strided GEMM: C += alpha * A * B
// A is M x K with stride ldA, B is K x N with stride ldB, C is M x N with stride ldC
void gemmAccum(std::size_t M, std::size_t N, std::size_t K, double alpha,
               const double* A, std::size_t ldA,
               const double* B, std::size_t ldB,
               double* C, std::size_t ldC) {
    if (M == 0 || N == 0 || K == 0) return;
    if (M < 8 || N < 8 || K < 8) {
        for (std::size_t i = 0; i < M; ++i) {
            const double* __restrict ai = A + i * ldA;
            double* __restrict ci = C + i * ldC;
            for (std::size_t k = 0; k < K; ++k) {
                const double aik = alpha * ai[k];
                if (aik == 0.0) continue;
                const double* __restrict bk = B + k * ldB;
                for (std::size_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
            }
        }
        return;
    }

    constexpr std::size_t kMC = 64;
    constexpr std::size_t kKC = 64;
    constexpr std::size_t kNC = 160;
    alignas(64) double bPack[kKC * kNC];

    for (std::size_t kb = 0; kb < K; kb += kKC) {
        const std::size_t kc = std::min(kKC, K - kb);
        for (std::size_t jb = 0; jb < N; jb += kNC) {
            const std::size_t nc = std::min(kNC, N - jb);
            const std::size_t nc8 = nc & ~static_cast<std::size_t>(7);
            for (std::size_t j = 0; j < nc8; j += 8) {
                double* __restrict dst = bPack + j * kc;
                for (std::size_t k = 0; k < kc; ++k) {
                    const double* __restrict src = B + (kb + k) * ldB + jb + j;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
                    dst += 8;
                }
            }
            for (std::size_t ib = 0; ib < M; ib += kMC) {
                const std::size_t mc = std::min(kMC, M - ib);
                std::size_t i = 0;
                for (; i + 3 < mc; i += 4) {
                    const double* a0 = A + (ib + i + 0) * ldA + kb;
                    const double* a1 = A + (ib + i + 1) * ldA + kb;
                    const double* a2 = A + (ib + i + 2) * ldA + kb;
                    const double* a3 = A + (ib + i + 3) * ldA + kb;
                    double* c0 = C + (ib + i + 0) * ldC + jb;
                    double* c1 = C + (ib + i + 1) * ldC + jb;
                    double* c2 = C + (ib + i + 2) * ldC + jb;
                    double* c3 = C + (ib + i + 3) * ldC + jb;
                    for (std::size_t j = 0; j < nc8; j += 8) {
                        gemmKernel4x8(kc, alpha, a0, a1, a2, a3, bPack + j * kc,
                                      c0 + j, c1 + j, c2 + j, c3 + j);
                    }
                    std::size_t jRem = nc8;
                    if (jRem + 4 <= nc) {
                        gemmKernel4x4(kc, alpha, a0, a1, a2, a3,
                                      B + kb * ldB + jb + jRem, ldB,
                                      c0 + jRem, c1 + jRem, c2 + jRem, c3 + jRem);
                        jRem += 4;
                    }
                    if (jRem < nc) {
                        for (std::size_t k = 0; k < kc; ++k) {
                            const double v0 = alpha * a0[k];
                            const double v1 = alpha * a1[k];
                            const double v2 = alpha * a2[k];
                            const double v3 = alpha * a3[k];
                            const double* __restrict bk = B + (kb + k) * ldB + jb;
                            for (std::size_t j = jRem; j < nc; ++j) {
                                const double bkj = bk[j];
                                c0[j] += v0 * bkj;
                                c1[j] += v1 * bkj;
                                c2[j] += v2 * bkj;
                                c3[j] += v3 * bkj;
                            }
                        }
                    }
                }
                for (; i < mc; ++i) {
                    const double* __restrict ai = A + (ib + i) * ldA + kb;
                    double* __restrict ci = C + (ib + i) * ldC + jb;
                    for (std::size_t k = 0; k < kc; ++k) {
                        const double aik = alpha * ai[k];
                        if (aik == 0.0) continue;
                        const double* __restrict bk = B + (kb + k) * ldB + jb;
                        for (std::size_t j = 0; j < nc; ++j) ci[j] += aik * bk[j];
                    }
                }
            }
        }
    }
}

} // namespace

DenseMatrix DenseMatrix::matmul(const DenseMatrix& other) const {
    if (cols != other.rows) {
        throw std::invalid_argument("DenseMatrix::matmul dimension mismatch");
    }
    DenseMatrix out(rows, other.cols, 0.0);
    gemmAccum(rows, other.cols, cols, 1.0,
              data.data(), cols, other.data.data(), other.cols,
              out.data.data(), other.cols);
    return out;
}

std::vector<double> DenseMatrix::matvec(const std::vector<double>& x) const {
    if (cols != x.size()) {
        throw std::invalid_argument("DenseMatrix::matvec dimension mismatch");
    }
    std::vector<double> out(rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < cols; ++j) {
            s += (*this)(i, j) * x[j];
        }
        out[i] = s;
    }
    return out;
}

namespace {

// Two-phase sparse-pivot-aware partial-pivoted RREF on flat row-major storage.
// Phase 1: Forward echelon using O(1) row-pointer swaps and sparse nzCols updates.
// Phase 2 (if fullRref): Backward elimination over ONLY the `rank` pivot rows,
// updating ONLY non-zero non-pivot columns of each pivot row.
// Writes rowPtr[0..rank-1] pointing to the `rank` reduced pivot rows inside `md`.
std::size_t rrefTwoPhase(double* __restrict md, std::size_t rows, std::size_t cols,
                         double tol, std::vector<std::size_t>& pivotCols,
                         std::vector<double*>& rowPtr, bool fullRref = true) {
    pivotCols.clear();
    rowPtr.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) rowPtr[r] = md + r * cols;
    if (rows == 0 || cols == 0) return 0;

    pivotCols.reserve(std::min(rows, cols));
    std::vector<std::size_t> nzCols;
    nzCols.reserve(cols);
    const double dropTol = tol * 1e-4;

    // Phase 1: Forward echelon (downward elimination only)
    std::size_t pivotRow = 0;
    for (std::size_t col = 0; col < cols && pivotRow < rows; ++col) {
        double maxVal = 0.0;
        std::size_t maxRow = pivotRow;
        for (std::size_t r = pivotRow; r < rows; ++r) {
            const double v = std::abs(rowPtr[r][col]);
            if (v > maxVal) {
                maxVal = v;
                maxRow = r;
            }
        }
        if (maxVal <= tol) continue;

        if (maxRow != pivotRow) {
            std::swap(rowPtr[pivotRow], rowPtr[maxRow]);
        }

        double* __restrict prow = rowPtr[pivotRow];
        const double invPiv = 1.0 / prow[col];
        prow[col] = 1.0;
        nzCols.clear();
        for (std::size_t c = col + 1; c < cols; ++c) {
            const double v = prow[c] * invPiv;
            if (std::abs(v) <= dropTol) {
                prow[c] = 0.0;
            } else {
                prow[c] = v;
                nzCols.push_back(c);
            }
        }

        const std::size_t remCols = cols - (col + 1);
        const std::size_t nnz = nzCols.size();
        if (nnz == 0) {
            for (std::size_t r = pivotRow + 1; r < rows; ++r) {
                rowPtr[r][col] = 0.0;
            }
        } else if (nnz * 4 < remCols) {
            const std::size_t* __restrict nz = nzCols.data();
            for (std::size_t r = pivotRow + 1; r < rows; ++r) {
                double* __restrict rrow = rowPtr[r];
                const double factor = rrow[col];
                rrow[col] = 0.0;
                if (std::abs(factor) <= tol) continue;
                for (std::size_t k = 0; k < nnz; ++k) {
                    const std::size_t c = nz[k];
                    rrow[c] -= factor * prow[c];
                }
            }
        } else {
            for (std::size_t r = pivotRow + 1; r < rows; ++r) {
                double* __restrict rrow = rowPtr[r];
                const double factor = rrow[col];
                rrow[col] = 0.0;
                if (std::abs(factor) <= tol) continue;
                for (std::size_t c = col + 1; c < cols; ++c) {
                    rrow[c] -= factor * prow[c];
                }
            }
        }

        pivotCols.push_back(col);
        ++pivotRow;
    }

    const std::size_t rank = pivotRow;
    if (!fullRref) return rank;

    // Phase 2: Backward RREF over ONLY the `rank` pivot rows!
    // Each row p has zeros in all pivot columns > pivotCols[p], so nzCols is tiny (only free cols).
    for (std::size_t p = rank; p-- > 0;) {
        const std::size_t pcol = pivotCols[p];
        double* __restrict prow = rowPtr[p];
        nzCols.clear();
        for (std::size_t c = pcol + 1; c < cols; ++c) {
            const double v = prow[c];
            if (std::abs(v) <= tol) {
                prow[c] = 0.0;
            } else {
                nzCols.push_back(c);
            }
        }
        if (p == 0) break;
        const std::size_t nnz = nzCols.size();
        const std::size_t remCols = cols - (pcol + 1);
        if (nnz == 0) {
            for (std::size_t r = 0; r < p; ++r) rowPtr[r][pcol] = 0.0;
        } else if (nnz * 4 < remCols) {
            const std::size_t* __restrict nz = nzCols.data();
            for (std::size_t r = 0; r < p; ++r) {
                double* __restrict rrow = rowPtr[r];
                const double factor = rrow[pcol];
                rrow[pcol] = 0.0;
                if (std::abs(factor) <= tol) continue;
                for (std::size_t k = 0; k < nnz; ++k) {
                    const std::size_t c = nz[k];
                    rrow[c] -= factor * prow[c];
                }
            }
        } else {
            for (std::size_t r = 0; r < p; ++r) {
                double* __restrict rrow = rowPtr[r];
                const double factor = rrow[pcol];
                rrow[pcol] = 0.0;
                if (std::abs(factor) <= tol) continue;
                for (std::size_t c = pcol + 1; c < cols; ++c) {
                    rrow[c] -= factor * prow[c];
                }
            }
        }
    }
    return rank;
}

} // namespace

RrefResult DenseLinAlg::rref(const DenseMatrix& A, double tol) {
    RrefResult res;
    if (A.rows == 0 || A.cols == 0) {
        res.reduced = A;
        return res;
    }
    DenseMatrix work = A;
    std::vector<double*> rowPtr;
    res.rank = rrefTwoPhase(work.data.data(), A.rows, A.cols, tol, res.pivotCols, rowPtr, true);
    res.reduced = DenseMatrix(A.rows, A.cols, 0.0);
    double* __restrict out = res.reduced.data.data();
    for (std::size_t p = 0; p < res.rank; ++p) {
        const double* __restrict src = rowPtr[p];
        double* __restrict dst = out + p * A.cols;
        const std::size_t pcol = res.pivotCols[p];
        dst[pcol] = 1.0;
        for (std::size_t c = pcol + 1; c < A.cols; ++c) {
            const double v = src[c];
            if (std::abs(v) > tol) dst[c] = v;
        }
    }
    return res;
}

std::size_t DenseLinAlg::matrixRank(const DenseMatrix& A, double tol) {
    if (A.rows == 0 || A.cols == 0) return 0;
    DenseMatrix work = A;
    std::vector<std::size_t> pivots;
    std::vector<double*> rowPtr;
    return rrefTwoPhase(work.data.data(), work.rows, work.cols, tol, pivots, rowPtr, false);
}

DenseMatrix DenseLinAlg::leftNullspace(const DenseMatrix& N, double tol) {
    const std::size_t nRows = N.rows;
    const std::size_t nCols = N.cols;
    if (nRows == 0) return DenseMatrix(0, 0);
    if (nCols == 0) return DenseMatrix::identity(nRows);

    // 1. Row-major pass to find active (non-zero) columns of N
    const double* __restrict nd = N.data.data();
    std::vector<std::uint8_t> colActive(nCols, 0);
    for (std::size_t i = 0; i < nRows; ++i) {
        const double* __restrict row = nd + i * nCols;
        for (std::size_t j = 0; j < nCols; ++j) {
            if (std::abs(row[j]) > tol) colActive[j] = 1;
        }
    }
    std::vector<std::size_t> activeMap(nCols, nCols);
    std::size_t activeRows = 0;
    for (std::size_t j = 0; j < nCols; ++j) {
        if (colActive[j]) activeMap[j] = activeRows++;
    }
    if (activeRows == 0) return DenseMatrix::identity(nRows);

    // 2. Build compact N^T via cache-friendly row-major scatter (skipping zeros!)
    std::vector<double> ntData(activeRows * nRows, 0.0);
    double* __restrict ntd = ntData.data();
    for (std::size_t i = 0; i < nRows; ++i) {
        const double* __restrict row = nd + i * nCols;
        for (std::size_t j = 0; j < nCols; ++j) {
            const double v = row[j];
            if (std::abs(v) > tol) {
                ntd[activeMap[j] * nRows + i] = v;
            }
        }
    }

    std::vector<std::size_t> pivotCols;
    std::vector<double*> rowPtr;
    const std::size_t rank = rrefTwoPhase(ntd, activeRows, nRows, tol, pivotCols, rowPtr, true);
    const std::size_t nullity = nRows - rank;
    if (nullity == 0) return DenseMatrix(0, nRows);

    std::vector<std::uint8_t> isPivot(nRows, 0);
    for (std::size_t c : pivotCols) isPivot[c] = 1;

    DenseMatrix out(nullity, nRows, 0.0);
    std::size_t lawIdx = 0;
    for (std::size_t freeCol = 0; freeCol < nRows; ++freeCol) {
        if (isPivot[freeCol]) continue;
        double* __restrict rowOut = out.data.data() + lawIdx * nRows;
        rowOut[freeCol] = 1.0;
        for (std::size_t p = 0; p < rank; ++p) {
            const double v = -rowPtr[p][freeCol];
            if (std::abs(v) > tol) rowOut[pivotCols[p]] = v;
        }
        for (std::size_t i = 0; i < nRows; ++i) {
            if (std::abs(rowOut[i]) > tol) {
                if (rowOut[i] < 0.0) {
                    for (std::size_t k = i; k < nRows; ++k) rowOut[k] = -rowOut[k];
                }
                break;
            }
        }
        for (std::size_t i = 0; i < nRows; ++i) {
            double& x = rowOut[i];
            if (std::abs(x) <= tol) {
                x = 0.0;
            } else {
                const double rounded = std::round(x);
                if (std::abs(x - rounded) <= tol) x = rounded;
            }
        }
        ++lawIdx;
    }
    return out;
}

ConservedSubspaceResult DenseLinAlg::conservedSubspace(
    const DenseMatrix& stoichiometry,
    const std::vector<bool>& fixedSpecies,
    double tol) {
    ConservedSubspaceResult res;
    const std::size_t nSpecies = stoichiometry.rows;
    const std::size_t nRxns = stoichiometry.cols;
    res.fullDim = nSpecies;

    std::vector<std::size_t> dynIndices;
    dynIndices.reserve(nSpecies);
    for (std::size_t i = 0; i < nSpecies; ++i) {
        const bool isFixed = (i < fixedSpecies.size()) ? fixedSpecies[i] : false;
        if (isFixed) {
            res.fixedIndices.push_back(i);
        } else {
            dynIndices.push_back(i);
        }
    }

    const std::size_t nDyn = dynIndices.size();
    if (nDyn == 0 || nRxns == 0) {
        res.reducedDim = 0;
        res.L = DenseMatrix(nSpecies, 0, 0.0);
        res.conservationLaws = DenseMatrix(nDyn, nSpecies, 0.0);
        for (std::size_t k = 0; k < nDyn; ++k) {
            res.dependentIndices.push_back(dynIndices[k]);
            res.conservationLaws(k, dynIndices[k]) = 1.0;
        }
        return res;
    }

    const double* __restrict sd = stoichiometry.data.data();
    std::vector<std::uint8_t> rxnActive(nRxns, 0);
    for (std::size_t i = 0; i < nDyn; ++i) {
        const double* __restrict row = sd + dynIndices[i] * nRxns;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (std::abs(row[r]) > tol) rxnActive[r] = 1;
        }
    }
    std::vector<std::size_t> activeMap(nRxns, nRxns);
    std::size_t activeRxns = 0;
    for (std::size_t r = 0; r < nRxns; ++r) {
        if (rxnActive[r]) activeMap[r] = activeRxns++;
    }

    std::vector<std::size_t> pivotCols;
    std::vector<double*> rowPtr;
    std::vector<double> ntData;
    std::size_t rank = 0;
    if (activeRxns > 0) {
        ntData.assign(activeRxns * nDyn, 0.0);
        double* __restrict ntd = ntData.data();
        for (std::size_t i = 0; i < nDyn; ++i) {
            const double* __restrict row = sd + dynIndices[i] * nRxns;
            for (std::size_t r = 0; r < nRxns; ++r) {
                const double v = row[r];
                if (std::abs(v) > tol) {
                    ntd[activeMap[r] * nDyn + i] = v;
                }
            }
        }
        rank = rrefTwoPhase(ntd, activeRxns, nDyn, tol, pivotCols, rowPtr, true);
    }

    res.reducedDim = rank;
    std::vector<std::uint8_t> isPivotCol(nDyn, 0);
    for (std::size_t p = 0; p < pivotCols.size(); ++p) {
        const std::size_t col = pivotCols[p];
        isPivotCol[col] = 1;
        res.independentIndices.push_back(dynIndices[col]);
    }
    for (std::size_t i = 0; i < nDyn; ++i) {
        if (!isPivotCol[i]) {
            res.dependentIndices.push_back(dynIndices[i]);
        }
    }

    res.L = DenseMatrix(nSpecies, rank, 0.0);
    for (std::size_t p = 0; p < rank; ++p) {
        const std::size_t spIndep = dynIndices[pivotCols[p]];
        res.L(spIndep, p) = 1.0;
    }
    for (std::size_t col = 0; col < nDyn; ++col) {
        if (isPivotCol[col]) continue;
        const std::size_t spDep = dynIndices[col];
        for (std::size_t p = 0; p < rank; ++p) {
            const double val = rowPtr[p][col];
            res.L(spDep, p) = (std::abs(val) <= tol) ? 0.0 : val;
        }
    }

    const std::size_t nLaws = res.dependentIndices.size();
    res.conservationLaws = DenseMatrix(nLaws, nSpecies, 0.0);
    for (std::size_t l = 0; l < nLaws; ++l) {
        const std::size_t spDep = res.dependentIndices[l];
        res.conservationLaws(l, spDep) = 1.0;
        for (std::size_t p = 0; p < rank; ++p) {
            const double coeff = -res.L(spDep, p);
            if (std::abs(coeff) > tol) {
                res.conservationLaws(l, res.independentIndices[p]) = coeff;
            }
        }
    }

    return res;
}

namespace {

double maxMagnitude(const DenseMatrix& a) {
    double scale = 0.0;
    for (double v : a.data) {
        if (!std::isfinite(v)) throw std::invalid_argument("Expected finite matrix entries");
        scale = std::max(scale, std::abs(v));
    }
    return scale;
}

// Fused copy + row equilibration for square A (n x n).
// Writes equilibrated matrix to dst, optional invScaleOut[i] = 1/scale[i], optional rhsOut[i] = rhsIn[i]/scale[i].
bool copyAndEquilibrate(const DenseMatrix& A, double* __restrict dst,
                        double* __restrict invScaleOut,
                        const double* __restrict rhsIn,
                        double* __restrict rhsOut) {
    const std::size_t n = A.rows;
    const double* __restrict src = A.data.data();
    for (std::size_t i = 0; i < n; ++i) {
        const double* __restrict srow = src + i * n;
        double* __restrict drow = dst + i * n;
        double scale = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double v = srow[j];
            if (!std::isfinite(v)) return false;
            scale = std::max(scale, std::abs(v));
        }
        if (scale == 0.0) return false;
        const double invS = 1.0 / scale;
        if (invScaleOut) invScaleOut[i] = invS;
        for (std::size_t j = 0; j < n; ++j) drow[j] = srow[j] * invS;
        if (rhsIn && rhsOut) rhsOut[i] = rhsIn[i] * invS;
    }
    return true;
}

} // namespace

namespace {

// Blocked right-looking partial-pivoted LU factorization in place:
// P * M_in = L * U (unit lower L stored below diagonal, U on/above diagonal).
bool factorLUBlocked(double* lu, std::size_t n, std::size_t* perm, double pivotTol) {
    for (std::size_t i = 0; i < n; ++i) perm[i] = i;

    constexpr std::size_t kNB = 32;
    for (std::size_t k0 = 0; k0 < n; k0 += kNB) {
        const std::size_t k1 = std::min(k0 + kNB, n);
        const std::size_t nb = k1 - k0;

        // 1. Panel factorization on columns [k0, k1)
        for (std::size_t k = k0; k < k1; ++k) {
            double maxVal = std::abs(lu[k * n + k]);
            std::size_t maxRow = k;
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::abs(lu[i * n + k]);
                if (v > maxVal) {
                    maxVal = v;
                    maxRow = i;
                }
            }
            if (maxVal <= pivotTol) return false;
            double* __restrict rowK = lu + k * n;
            if (maxRow != k) {
                double* __restrict rowM = lu + maxRow * n;
                std::swap_ranges(rowK, rowK + n, rowM);
                std::swap(perm[k], perm[maxRow]);
            }
            const double invPiv = 1.0 / rowK[k];
            for (std::size_t i = k + 1; i < n; ++i) {
                double* __restrict ri = lu + i * n;
                const double f = ri[k] * invPiv;
                ri[k] = f;
                if (f == 0.0) continue;
                for (std::size_t j = k + 1; j < k1; ++j) {
                    ri[j] -= f * rowK[j];
                }
            }
        }

        if (k1 < n) {
            const std::size_t rem = n - k1;
            // 2. Solve L11 * U12 = A12
            for (std::size_t i = k0 + 1; i < k1; ++i) {
                double* __restrict ri = lu + i * n + k1;
                for (std::size_t k = k0; k < i; ++k) {
                    const double lik = lu[i * n + k];
                    if (lik == 0.0) continue;
                    const double* __restrict rk = lu + k * n + k1;
                    for (std::size_t j = 0; j < rem; ++j) {
                        ri[j] -= lik * rk[j];
                    }
                }
            }
            // 3. Trailing Schur update: A22 -= L21 * U12 via Level-3 GEMM
            gemmAccum(rem, rem, nb, -1.0,
                      lu + k1 * n + k0, n,
                      lu + k0 * n + k1, n,
                      lu + k1 * n + k1, n);
        }
    }
    return true;
}

} // namespace

bool DenseLinAlg::trySolveLU(const DenseMatrix& A, const std::vector<double>& b, std::vector<double>& x) {
    if (A.rows != A.cols || A.rows != b.size()) {
        return false;
    }
    const std::size_t n = A.rows;
    if (n == 0) {
        x.clear();
        return true;
    }

    constexpr double pivotTol = std::numeric_limits<double>::epsilon();

    // Small-matrix stack fast path (zero temporary heap allocations)
    if (n <= 24) {
        double md[24 * 24];
        double rd[24];
        const double* __restrict ad = A.data.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double* __restrict arow = ad + i * n;
            double* __restrict mrow = md + i * n;
            double scale = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                const double v = arow[j];
                if (!std::isfinite(v)) return false;
                scale = std::max(scale, std::abs(v));
                mrow[j] = v;
            }
            if (scale == 0.0) return false;
            const double invS = 1.0 / scale;
            for (std::size_t j = 0; j < n; ++j) mrow[j] *= invS;
            rd[i] = b[i] * invS;
        }
        for (std::size_t k = 0; k < n; ++k) {
            double maxVal = std::abs(md[k * n + k]);
            std::size_t maxRow = k;
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::abs(md[i * n + k]);
                if (v > maxVal) { maxVal = v; maxRow = i; }
            }
            if (maxVal <= pivotTol) return false;
            double* __restrict rowK = md + k * n;
            if (maxRow != k) {
                double* __restrict rowM = md + maxRow * n;
                for (std::size_t j = k; j < n; ++j) std::swap(rowK[j], rowM[j]);
                std::swap(rd[k], rd[maxRow]);
            }
            const double invPiv = 1.0 / rowK[k];
            const double rk = rd[k];
            for (std::size_t i = k + 1; i < n; ++i) {
                double* __restrict ri = md + i * n;
                const double factor = ri[k] * invPiv;
                if (factor == 0.0) continue;
                for (std::size_t j = k + 1; j < n; ++j) ri[j] -= factor * rowK[j];
                rd[i] -= factor * rk;
            }
        }
        x.resize(n);
        for (std::size_t idx = n; idx-- > 0;) {
            const double* __restrict row = md + idx * n;
            double sum = rd[idx];
            for (std::size_t j = idx + 1; j < n; ++j) sum -= row[j] * x[j];
            const double diag = row[idx];
            if (std::abs(diag) <= pivotTol) return false;
            x[idx] = sum / diag;
        }
        return true;
    }

    std::vector<double> mdVec(n * n);
    std::vector<double> rhs(n);
    if (!copyAndEquilibrate(A, mdVec.data(), nullptr, b.data(), rhs.data())) return false;

    double* __restrict md = mdVec.data();
    std::vector<std::size_t> perm(n);
    if (!factorLUBlocked(md, n, perm.data(), pivotTol)) return false;

    // Permute rhs and solve L * y = P * rhs, then U * x = y
    x.resize(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = rhs[perm[i]];
    for (std::size_t i = 0; i < n; ++i) {
        const double* __restrict row = md + i * n;
        double s = x[i];
        for (std::size_t j = 0; j < i; ++j) s -= row[j] * x[j];
        x[i] = s;
    }
    for (std::size_t idx = n; idx-- > 0;) {
        const double* __restrict row = md + idx * n;
        double sum = x[idx];
        for (std::size_t j = idx + 1; j < n; ++j) sum -= row[j] * x[j];
        const double diag = row[idx];
        if (std::abs(diag) <= pivotTol) return false;
        x[idx] = sum / diag;
    }
    return true;
}

std::vector<double> DenseLinAlg::solveLU(const DenseMatrix& A, const std::vector<double>& b) {
    std::vector<double> x;
    if (!trySolveLU(A, b, x)) {
        throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
    }
    return x;
}

bool DenseLinAlg::invertMatrix(const DenseMatrix& A, DenseMatrix& invOut) {
    if (A.rows != A.cols) return false;
    const std::size_t n = A.rows;
    invOut = DenseMatrix(n, n, 0.0);
    if (n == 0) return true;

    constexpr double pivotTol = std::numeric_limits<double>::epsilon();

    // Small-matrix stack fast path (zero temporary heap allocations)
    if (n <= 24) {
        double lu[24 * 24];
        double invScale[24];
        std::size_t perm[24];
        const double* __restrict ad = A.data.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double* __restrict arow = ad + i * n;
            double* __restrict row = lu + i * n;
            double scale = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                const double v = arow[j];
                if (!std::isfinite(v)) return false;
                scale = std::max(scale, std::abs(v));
                row[j] = v;
            }
            if (scale == 0.0) return false;
            const double invS = 1.0 / scale;
            invScale[i] = invS;
            for (std::size_t j = 0; j < n; ++j) row[j] *= invS;
            perm[i] = i;
        }
        for (std::size_t k = 0; k < n; ++k) {
            double maxVal = std::abs(lu[k * n + k]);
            std::size_t maxRow = k;
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::abs(lu[i * n + k]);
                if (v > maxVal) { maxVal = v; maxRow = i; }
            }
            if (maxVal <= pivotTol) return false;
            double* __restrict rowK = lu + k * n;
            if (maxRow != k) {
                double* __restrict rowM = lu + maxRow * n;
                for (std::size_t j = 0; j < n; ++j) std::swap(rowK[j], rowM[j]);
                std::swap(perm[k], perm[maxRow]);
            }
            const double invPiv = 1.0 / rowK[k];
            for (std::size_t i = k + 1; i < n; ++i) {
                double* __restrict ri = lu + i * n;
                const double f = ri[k] * invPiv;
                ri[k] = f;
                if (f == 0.0) continue;
                for (std::size_t j = k + 1; j < n; ++j) ri[j] -= f * rowK[j];
            }
        }
        // Solve L * Y = I (lower triangular, only j <= i!), then U * X = Y, then scatter X * P * D
        double X[24 * 24] = {};
        for (std::size_t i = 0; i < n; ++i) {
            X[i * n + i] = 1.0;
            double* __restrict xi = X + i * n;
            for (std::size_t k = 0; k < i; ++k) {
                const double lik = lu[i * n + k];
                if (lik == 0.0) continue;
                const double* __restrict xk = X + k * n;
                for (std::size_t j = 0; j <= k; ++j) xi[j] -= lik * xk[j];
            }
        }
        for (std::size_t k = n; k-- > 0;) {
            const double diag = lu[k * n + k];
            if (std::abs(diag) <= pivotTol) return false;
            const double invD = 1.0 / diag;
            double* __restrict xk = X + k * n;
            for (std::size_t j = 0; j < n; ++j) xk[j] *= invD;
            for (std::size_t i = 0; i < k; ++i) {
                const double uik = lu[i * n + k];
                if (uik == 0.0) continue;
                double* __restrict xi = X + i * n;
                for (std::size_t j = 0; j < n; ++j) xi[j] -= uik * xk[j];
            }
        }
        double* __restrict out = invOut.data.data();
        for (std::size_t i = 0; i < n; ++i) {
            double* __restrict oi = out + i * n;
            const double* __restrict xi = X + i * n;
            for (std::size_t j = 0; j < n; ++j) {
                const std::size_t col = perm[j];
                oi[col] = xi[j] * invScale[col];
            }
        }
        return true;
    }

    std::vector<double> luVec(n * n);
    std::vector<double> invScale(n, 0.0);
    if (!copyAndEquilibrate(A, luVec.data(), invScale.data(), nullptr, nullptr)) return false;
    double* __restrict lu = luVec.data();

    std::vector<std::size_t> perm(n);
    if (!factorLUBlocked(lu, n, perm.data(), pivotTol)) return false;

    // Exploit lower-triangular structure of L^{-1}:
    // Step 1: Compute Y = L^{-1} (strictly lower triangular + unit diag -> only cols 0..k1!)
    DenseMatrix Xmat(n, n, 0.0);
    double* __restrict X = Xmat.data.data();
    for (std::size_t i = 0; i < n; ++i) X[i * n + i] = 1.0;

    constexpr std::size_t kNB = 32;
    for (std::size_t k0 = 0; k0 < n; k0 += kNB) {
        const std::size_t k1 = std::min(k0 + kNB, n);
        const std::size_t nb = k1 - k0;
        for (std::size_t i = k0 + 1; i < k1; ++i) {
            double* __restrict yi = X + i * n;
            for (std::size_t k = k0; k < i; ++k) {
                const double lik = lu[i * n + k];
                if (lik == 0.0) continue;
                const double* __restrict yk = X + k * n;
                for (std::size_t j = 0; j <= k; ++j) yi[j] -= lik * yk[j];
            }
        }
        if (k1 < n) {
            // Only columns [0, k1) are non-zero in X[k0..k1, :] -> saves 50% of forward TRSM FLOPs!
            gemmAccum(n - k1, k1, nb, -1.0,
                      lu + k1 * n + k0, n,
                      X + k0 * n, n,
                      X + k1 * n, n);
        }
    }

    // Step 2: Blocked backward solve U * X = Y
    for (std::size_t k1 = n; k1 > 0;) {
        const std::size_t k0 = (k1 > kNB) ? (k1 - kNB) : 0;
        const std::size_t nb = k1 - k0;
        for (std::size_t i = k1; i-- > k0;) {
            double* __restrict xi = X + i * n;
            for (std::size_t k = i + 1; k < k1; ++k) {
                const double uik = lu[i * n + k];
                if (uik == 0.0) continue;
                const double* __restrict xk = X + k * n;
                for (std::size_t j = 0; j < n; ++j) xi[j] -= uik * xk[j];
            }
            const double diag = lu[i * n + i];
            if (std::abs(diag) <= pivotTol) return false;
            const double invD = 1.0 / diag;
            for (std::size_t j = 0; j < n; ++j) xi[j] *= invD;
        }
        if (k0 > 0) {
            gemmAccum(k0, n, nb, -1.0,
                      lu + k0, n,
                      X + k0 * n, n,
                      X, n);
        }
        k1 = k0;
    }

    // Step 3: Permute & scale columns: invOut(i, perm[j]) = X(i, j) * invScale[perm[j]]
    std::vector<double> colScale(n);
    for (std::size_t j = 0; j < n; ++j) colScale[j] = invScale[perm[j]];
    double* __restrict out = invOut.data.data();
    for (std::size_t i = 0; i < n; ++i) {
        double* __restrict oi = out + i * n;
        const double* __restrict xi = X + i * n;
        for (std::size_t j = 0; j < n; ++j) {
            oi[perm[j]] = xi[j] * colScale[j];
        }
    }
    return true;
}

namespace {

void qrUnblockedCore(double* __restrict rd, double* __restrict qd,
                     std::size_t m, std::size_t n, std::size_t limit,
                     double* __restrict V, double* __restrict betas, double* __restrict w) {
    for (std::size_t k = 0; k < limit; ++k) {
        double colMax = 0.0;
        for (std::size_t i = k; i < m; ++i) colMax = std::max(colMax, std::abs(rd[i * n + k]));
        if (colMax == 0.0) continue;
        const double invMax = 1.0 / colMax;
        double* __restrict vk = V + k * m;
        double sumSq = 0.0;
        for (std::size_t i = k; i < m; ++i) {
            const double s = rd[i * n + k] * invMax;
            vk[i] = s;
            sumSq += s * s;
        }
        const double normS = std::sqrt(sumSq);
        const double x0 = vk[k];
        const double alphaS = (x0 >= 0.0) ? -normS : normS;
        vk[k] = x0 - alphaS;
        const double vNorm2 = sumSq - x0 * x0 + vk[k] * vk[k];
        if (vNorm2 == 0.0) continue;
        const double beta = 2.0 / vNorm2;
        betas[k] = beta;
        rd[k * n + k] = alphaS * colMax;
        for (std::size_t i = k + 1; i < m; ++i) rd[i * n + k] = 0.0;
        if (k + 1 < n) {
            for (std::size_t j = k + 1; j < n; ++j) w[j] = 0.0;
            for (std::size_t i = k; i < m; ++i) {
                const double vi = vk[i];
                const double* __restrict ri = rd + i * n;
                for (std::size_t j = k + 1; j < n; ++j) w[j] += vi * ri[j];
            }
            for (std::size_t i = k; i < m; ++i) {
                const double bvi = beta * vk[i];
                double* __restrict ri = rd + i * n;
                for (std::size_t j = k + 1; j < n; ++j) ri[j] -= bvi * w[j];
            }
        }
    }
    for (std::size_t k = limit; k-- > 0;) {
        const double beta = betas[k];
        if (beta == 0.0) continue;
        const double* __restrict vk = V + k * m;
        for (std::size_t j = k; j < m; ++j) w[j] = 0.0;
        for (std::size_t i = k; i < m; ++i) {
            const double vi = vk[i];
            const double* __restrict qi = qd + i * m;
            for (std::size_t j = k; j < m; ++j) w[j] += vi * qi[j];
        }
        for (std::size_t i = k; i < m; ++i) {
            const double bvi = beta * vk[i];
            double* __restrict qi = qd + i * m;
            for (std::size_t j = k; j < m; ++j) qi[j] -= bvi * w[j];
        }
    }
}

} // namespace

void DenseLinAlg::qrDecomposition(const DenseMatrix& A, DenseMatrix& Q, DenseMatrix& R) {
    const std::size_t m = A.rows;
    const std::size_t n = A.cols;
    Q = DenseMatrix::identity(m);
    R = A;
    const std::size_t limit = std::min(m, n);
    if (limit == 0) return;

    double* __restrict rd = R.data.data();
    double* __restrict qd = Q.data.data();

    if (m <= 24 && n <= 24) {
        double V[24 * 24] = {};
        double betas[24] = {};
        double w[24];
        qrUnblockedCore(rd, qd, m, n, limit, V, betas, w);
        return;
    }

    if (limit < 24 || m < 32) {
        std::vector<double> V(limit * m, 0.0);
        std::vector<double> betas(limit, 0.0);
        std::vector<double> w(std::max(n, m), 0.0);
        qrUnblockedCore(rd, qd, m, n, limit, V.data(), betas.data(), w.data());
        return;
    }

    // Compact WY Block Householder QR (NB = 24), caching T panels for backward Q accumulation
    constexpr std::size_t kNB = 24;
    const std::size_t numPanels = (limit + kNB - 1) / kNB;
    std::vector<double> Vstore(limit * m, 0.0);
    std::vector<double> betas(limit, 0.0);
    std::vector<double> Tstore(numPanels * kNB * kNB, 0.0);
    std::vector<double> w(n, 0.0);
    std::vector<double> Vmat(m * kNB, 0.0);
    std::vector<double> VTmat(kNB * m, 0.0);
    std::vector<double> Wtmp(kNB * std::max(n, m), 0.0);
    std::vector<double> Ztmp(kNB * std::max(n, m), 0.0);

    for (std::size_t pidx = 0; pidx < numPanels; ++pidx) {
        const std::size_t k0 = pidx * kNB;
        const std::size_t k1 = std::min(k0 + kNB, limit);
        const std::size_t nb = k1 - k0;
        const std::size_t mRem = m - k0;

        for (std::size_t j = 0; j < nb; ++j) {
            const std::size_t k = k0 + j;
            double colMax = 0.0;
            for (std::size_t i = k; i < m; ++i) colMax = std::max(colMax, std::abs(rd[i * n + k]));
            if (colMax == 0.0) continue;
            const double invMax = 1.0 / colMax;
            double* vk = Vstore.data() + k * m;
            double sumSq = 0.0;
            for (std::size_t i = k; i < m; ++i) {
                const double s = rd[i * n + k] * invMax;
                vk[i] = s;
                sumSq += s * s;
            }
            const double normS = std::sqrt(sumSq);
            const double x0 = vk[k];
            const double alphaS = (x0 >= 0.0) ? -normS : normS;
            vk[k] = x0 - alphaS;
            const double vNorm2 = sumSq - x0 * x0 + vk[k] * vk[k];
            if (vNorm2 == 0.0) continue;
            const double beta = 2.0 / vNorm2;
            betas[k] = beta;
            rd[k * n + k] = alphaS * colMax;
            for (std::size_t i = k + 1; i < m; ++i) rd[i * n + k] = 0.0;

            if (k + 1 < k1) {
                std::fill(w.begin() + static_cast<std::ptrdiff_t>(k + 1),
                          w.begin() + static_cast<std::ptrdiff_t>(k1), 0.0);
                for (std::size_t i = k; i < m; ++i) {
                    const double vi = vk[i];
                    const double* __restrict ri = rd + i * n;
                    for (std::size_t c = k + 1; c < k1; ++c) w[c] += vi * ri[c];
                }
                for (std::size_t i = k; i < m; ++i) {
                    const double bvi = beta * vk[i];
                    double* __restrict ri = rd + i * n;
                    for (std::size_t c = k + 1; c < k1; ++c) ri[c] -= bvi * w[c];
                }
            }
        }

        // Build upper-triangular T once per panel and cache in Tstore
        double* Tmat = Tstore.data() + pidx * kNB * kNB;
        std::fill(VTmat.begin(), VTmat.begin() + static_cast<std::ptrdiff_t>(nb * mRem), 0.0);
        for (std::size_t j = 0; j < nb; ++j) {
            const double* vk = Vstore.data() + (k0 + j) * m;
            double* vtRow = VTmat.data() + j * mRem;
            for (std::size_t i = j; i < mRem; ++i) vtRow[i] = vk[k0 + i];
        }
        for (std::size_t j = 0; j < nb; ++j) {
            const double bj = betas[k0 + j];
            if (bj == 0.0) continue;
            Tmat[j * nb + j] = bj;
            double colDot[kNB];
            const double* vj = VTmat.data() + j * mRem;
            for (std::size_t p = 0; p < j; ++p) {
                const double* vp = VTmat.data() + p * mRem;
                double d = 0.0;
                for (std::size_t i = j; i < mRem; ++i) d += vp[i] * vj[i];
                colDot[p] = -bj * d;
            }
            for (std::size_t r = 0; r < j; ++r) {
                double s = 0.0;
                for (std::size_t p = r; p < j; ++p) s += Tmat[r * nb + p] * colDot[p];
                Tmat[r * nb + j] = s;
            }
        }

        if (k1 < n) {
            const std::size_t nRem = n - k1;
            std::fill(Vmat.begin(), Vmat.begin() + static_cast<std::ptrdiff_t>(mRem * nb), 0.0);
            for (std::size_t j = 0; j < nb; ++j) {
                const double* vtRow = VTmat.data() + j * mRem;
                for (std::size_t i = j; i < mRem; ++i) Vmat[i * nb + j] = vtRow[i];
            }
            std::fill(Wtmp.begin(), Wtmp.begin() + static_cast<std::ptrdiff_t>(nb * nRem), 0.0);
            gemmAccum(nb, nRem, mRem, 1.0, VTmat.data(), mRem, rd + k0 * n + k1, n, Wtmp.data(), nRem);
            std::fill(Ztmp.begin(), Ztmp.begin() + static_cast<std::ptrdiff_t>(nb * nRem), 0.0);
            for (std::size_t r = 0; r < nb; ++r) {
                double* __restrict zr = Ztmp.data() + r * nRem;
                for (std::size_t p = 0; p <= r; ++p) {
                    const double tpr = Tmat[p * nb + r];
                    if (tpr == 0.0) continue;
                    const double* __restrict wp = Wtmp.data() + p * nRem;
                    for (std::size_t c = 0; c < nRem; ++c) zr[c] += tpr * wp[c];
                }
            }
            gemmAccum(mRem, nRem, nb, -1.0, Vmat.data(), nb, Ztmp.data(), nRem, rd + k0 * n + k1, n);
        }
    }

    // Backward Blocked Q accumulation reusing cached Tstore; first panel skips V^T * I GEMM!
    for (std::size_t pidx = numPanels; pidx-- > 0;) {
        const std::size_t k0 = pidx * kNB;
        const std::size_t k1 = std::min(k0 + kNB, limit);
        const std::size_t nb = k1 - k0;
        const std::size_t mRem = m - k0;
        const double* Tmat = Tstore.data() + pidx * kNB * kNB;

        std::fill(Vmat.begin(), Vmat.begin() + static_cast<std::ptrdiff_t>(mRem * nb), 0.0);
        std::fill(VTmat.begin(), VTmat.begin() + static_cast<std::ptrdiff_t>(nb * mRem), 0.0);
        for (std::size_t j = 0; j < nb; ++j) {
            const double* vk = Vstore.data() + (k0 + j) * m;
            double* vtRow = VTmat.data() + j * mRem;
            for (std::size_t i = j; i < mRem; ++i) {
                const double val = vk[k0 + i];
                Vmat[i * nb + j] = val;
                vtRow[i] = val;
            }
        }

        const double* Wptr = nullptr;
        if (pidx + 1 == numPanels) {
            // Q[k0..m, k0..m] is currently I -> V^T * I = V^T directly!
            Wptr = VTmat.data();
        } else {
            std::fill(Wtmp.begin(), Wtmp.begin() + static_cast<std::ptrdiff_t>(nb * mRem), 0.0);
            gemmAccum(nb, mRem, mRem, 1.0, VTmat.data(), mRem, qd + k0 * m + k0, m, Wtmp.data(), mRem);
            Wptr = Wtmp.data();
        }
        std::fill(Ztmp.begin(), Ztmp.begin() + static_cast<std::ptrdiff_t>(nb * mRem), 0.0);
        for (std::size_t r = 0; r < nb; ++r) {
            double* __restrict zr = Ztmp.data() + r * mRem;
            for (std::size_t p = r; p < nb; ++p) {
                const double trp = Tmat[r * nb + p];
                if (trp == 0.0) continue;
                const double* __restrict wp = Wptr + p * mRem;
                for (std::size_t c = 0; c < mRem; ++c) zr[c] += trp * wp[c];
            }
        }
        gemmAccum(mRem, mRem, nb, -1.0, Vmat.data(), nb, Ztmp.data(), mRem, qd + k0 * m + k0, m);
    }
}

namespace {

inline double fastHypot(double a, double b) noexcept {
    double ax = std::abs(a);
    double ay = std::abs(b);
    if (ax < ay) std::swap(ax, ay);
    if (ax == 0.0) return 0.0;
    const double r = ay / ax;
    return ax * std::sqrt(1.0 + r * r);
}

// Golub-Kahan Householder Bidiagonalization + Implicit QR SVD (Chan / Golub-Reinsch)
// on scaled O(1) matrix A (m x n, m >= n).
// Produces full orthonormal U (m x m), full orthonormal V (n x n), and descending singular values sigma (size n).
// Uses transposed UT (m x m) and VT (n x n) during Givens chasing for 100% contiguous row-major updates!
void golubKahanSvdCore(const double* __restrict A, std::size_t m, std::size_t n,
                       DenseMatrix& Uout, DenseMatrix& Vout,
                       std::vector<double>& sigma) {
    std::vector<double> B(A, A + m * n);
    std::vector<double> s(n, 0.0);
    std::vector<double> e(n, 0.0);
    std::vector<double> work(std::max(m, n), 0.0);

    // Store Householder vectors for backward accumulation of UT (m x m) and VT (n x n)
    const std::size_t nct = std::min(m > 0 ? m - 1 : 0, n);
    const std::size_t nrt = (n > 2) ? (n - 2) : 0;
    const std::size_t kMax = std::max(nct, nrt);

    std::vector<double> Uvecs(nct * m, 0.0);
    std::vector<double> uBetas(nct, 0.0);
    std::vector<double> Vvecs(nrt * n, 0.0);
    std::vector<double> vBetas(nrt, 0.0);

    // 1. Reduce B (m x n) to upper bidiagonal (s[0..n-1], e[0..n-2]) via row-major Householder transforms
    for (std::size_t k = 0; k < kMax; ++k) {
        if (k < nct) {
            double colMax = 0.0;
            for (std::size_t i = k; i < m; ++i) colMax = std::max(colMax, std::abs(B[i * n + k]));
            if (colMax != 0.0) {
                const double invMax = 1.0 / colMax;
                double* uk = Uvecs.data() + k * m;
                double sumSq = 0.0;
                for (std::size_t i = k; i < m; ++i) {
                    const double val = B[i * n + k] * invMax;
                    uk[i] = val;
                    sumSq += val * val;
                }
                const double normS = std::sqrt(sumSq);
                const double x0 = uk[k];
                const double alphaS = (x0 >= 0.0) ? -normS : normS;
                uk[k] = x0 - alphaS;
                const double vNorm2 = sumSq - x0 * x0 + uk[k] * uk[k];
                const double beta = (vNorm2 > 0.0) ? (2.0 / vNorm2) : 0.0;
                uBetas[k] = beta;
                s[k] = alphaS * colMax;
                if (beta != 0.0 && k + 1 < n) {
                    // Contiguous row-major left-apply: work[j] = sum_{i=k}^{m-1} uk[i] * B(i, j)
                    std::fill(work.begin() + static_cast<std::ptrdiff_t>(k + 1),
                              work.begin() + static_cast<std::ptrdiff_t>(n), 0.0);
                    for (std::size_t i = k; i < m; ++i) {
                        const double ui = uk[i];
                        const double* __restrict bi = B.data() + i * n;
                        for (std::size_t j = k + 1; j < n; ++j) work[j] += ui * bi[j];
                    }
                    for (std::size_t i = k; i < m; ++i) {
                        const double bui = beta * uk[i];
                        double* __restrict bi = B.data() + i * n;
                        for (std::size_t j = k + 1; j < n; ++j) bi[j] -= bui * work[j];
                    }
                }
            } else {
                s[k] = 0.0;
            }
        }
        if (k < nrt) {
            double rowMax = 0.0;
            const double* __restrict bk = B.data() + k * n;
            for (std::size_t j = k + 1; j < n; ++j) rowMax = std::max(rowMax, std::abs(bk[j]));
            if (rowMax != 0.0) {
                const double invMax = 1.0 / rowMax;
                double* vk = Vvecs.data() + k * n;
                double sumSq = 0.0;
                for (std::size_t j = k + 1; j < n; ++j) {
                    const double val = bk[j] * invMax;
                    vk[j] = val;
                    sumSq += val * val;
                }
                const double normS = std::sqrt(sumSq);
                const double x0 = vk[k + 1];
                const double alphaS = (x0 >= 0.0) ? -normS : normS;
                vk[k + 1] = x0 - alphaS;
                const double vNorm2 = sumSq - x0 * x0 + vk[k + 1] * vk[k + 1];
                const double beta = (vNorm2 > 0.0) ? (2.0 / vNorm2) : 0.0;
                vBetas[k] = beta;
                e[k] = alphaS * rowMax;
                if (beta != 0.0 && k + 1 < m) {
                    // Contiguous row-major right-apply: B(i, k+1..n) -= (beta * dot(B(i, k+1..n), vk)) * vk
                    for (std::size_t i = k + 1; i < m; ++i) {
                        double* __restrict bi = B.data() + i * n;
                        double dot = 0.0;
                        for (std::size_t j = k + 1; j < n; ++j) dot += bi[j] * vk[j];
                        const double coeff = beta * dot;
                        for (std::size_t j = k + 1; j < n; ++j) bi[j] -= coeff * vk[j];
                    }
                }
            } else {
                e[k] = 0.0;
            }
        }
    }

    // Fill final diagonal & superdiagonal entries not touched by Householder loop
    if (nct < n) s[nct] = B[nct * n + nct];
    if (n >= 2) e[n - 2] = B[(n - 2) * n + (n - 1)];
    e[n - 1] = 0.0;

    // 2. Accumulate full orthonormal UT (m x m, rows = columns of U) backward!
    // Since U = H_0 * ... * H_{nct-1}, U^T = H_{nct-1} * ... * H_0.
    // Applying H_k from the right to U^T: U^T(r, k..m) -= beta * dot(U^T(r, k..m), uk) * uk
    // Starting from k = nct-1 down to 0, U^T starts as I_m, and only rows r >= k are non-identity!
    // Wait: (H_0 ... H_{nct-1})^T = H_{nct-1} ... H_0, so applying H_k from the LEFT to U
    // is equivalent to applying H_k from the RIGHT to UT!
    // Actually: U = I; for k = nct-1..0: U = H_k * U => UT = UT * H_k (right apply, contiguous rows r in k..m-1!).
    std::vector<double> UT(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) UT[i * m + i] = 1.0;
    for (std::size_t k = nct; k-- > 0;) {
        const double beta = uBetas[k];
        if (beta == 0.0) continue;
        const double* __restrict uk = Uvecs.data() + k * m;
        // For r >= k: UT(r, k..m) -= beta * dot(UT(r, k..m), uk[k..m]) * uk[k..m]
        for (std::size_t r = k; r < m; ++r) {
            double* __restrict ur = UT.data() + r * m;
            double dot = 0.0;
            for (std::size_t c = k; c < m; ++c) dot += ur[c] * uk[c];
            const double coeff = beta * dot;
            for (std::size_t c = k; c < m; ++c) ur[c] -= coeff * uk[c];
        }
    }

    // 3. Accumulate full orthonormal VT (n x n, rows = columns of V) backward!
    std::vector<double> VT(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) VT[i * n + i] = 1.0;
    for (std::size_t k = nrt; k-- > 0;) {
        const double beta = vBetas[k];
        if (beta == 0.0) continue;
        const double* __restrict vk = Vvecs.data() + k * n;
        for (std::size_t r = k + 1; r < n; ++r) {
            double* __restrict vr = VT.data() + r * n;
            double dot = 0.0;
            for (std::size_t c = k + 1; c < n; ++c) dot += vr[c] * vk[c];
            const double coeff = beta * dot;
            for (std::size_t c = k + 1; c < n; ++c) vr[c] -= coeff * vk[c];
        }
    }

    // 4. Golub-Kahan Implicit QR iteration on upper bidiagonal (s, e)
    const double eps = std::numeric_limits<double>::epsilon();
    const double tiny = std::numeric_limits<double>::min() / eps;
    std::size_t p = n;
    int iter = 0;

    while (p > 0) {
        std::size_t k = 0;
        int kase = 0;
        // Scan backwards for negligible e[k] or s[k]
        for (std::size_t idx = p; idx-- > 0;) {
            if (idx == 0) {
                k = 0;
                break;
            }
            const std::size_t km1 = idx - 1;
            if (std::abs(e[km1]) <= tiny + eps * (std::abs(s[km1]) + std::abs(s[idx]))) {
                e[km1] = 0.0;
                k = idx;
                break;
            }
        }
        if (k == p - 1) {
            kase = 4; // Converged singular value at p - 1
        } else {
            // Check if any s[ks] in [k, p-1] is negligible
            std::size_t ks = p;
            for (std::size_t idx = p; idx-- > k;) {
                double t = (idx != p - 1 ? std::abs(e[idx]) : 0.0) +
                           (idx != k ? std::abs(e[idx - 1]) : 0.0);
                if (std::abs(s[idx]) <= tiny + eps * t) {
                    s[idx] = 0.0;
                    ks = idx;
                    break;
                }
            }
            if (ks == p) {
                kase = 3; // QR step on [k, p-1]
            } else if (ks == p - 1) {
                kase = 1; // Deflate negligible s[p-1]
            } else {
                kase = 2; // Split at negligible s[ks]
                k = ks;
            }
        }

        if (kase == 1) {
            // Deflate negligible s[p-1]: chase e[p-2] upward to zero via right Givens rotations on VT
            double f = e[p - 2];
            e[p - 2] = 0.0;
            for (std::size_t j = p - 1; j-- > k;) {
                const double t = fastHypot(s[j], f);
                const double invT = 1.0 / t;
                const double cs = s[j] * invT;
                const double sn = f * invT;
                s[j] = t;
                if (j != k) {
                    f = -sn * e[j - 1];
                    e[j - 1] = cs * e[j - 1];
                }
                double* __restrict vj = VT.data() + j * n;
                double* __restrict vp = VT.data() + (p - 1) * n;
                for (std::size_t i = 0; i < n; ++i) {
                    const double a0 = vj[i];
                    const double a1 = vp[i];
                    vj[i] = cs * a0 + sn * a1;
                    vp[i] = -sn * a0 + cs * a1;
                }
            }
        } else if (kase == 2) {
            // Split at negligible s[k]: chase e[k] rightward to zero via left Givens rotations on UT
            double f = e[k];
            e[k] = 0.0;
            for (std::size_t j = k + 1; j < p; ++j) {
                const double t = fastHypot(s[j], f);
                const double invT = 1.0 / t;
                const double cs = s[j] * invT;
                const double sn = f * invT;
                s[j] = t;
                f = -sn * e[j];
                e[j] = cs * e[j];
                double* __restrict uj = UT.data() + j * m;
                double* __restrict uk = UT.data() + k * m;
                for (std::size_t i = 0; i < m; ++i) {
                    const double a0 = uj[i];
                    const double a1 = uk[i];
                    uj[i] = cs * a0 + sn * a1;
                    uk[i] = -sn * a0 + cs * a1;
                }
            }
        } else if (kase == 3) {
            // One Golub-Kahan QR step with Wilkinson shift on [k, p-1]
            ++iter;
            if (iter > 100 * static_cast<int>(n) + 100) break;
            const double scale = std::max({std::abs(s[p - 1]), std::abs(s[p - 2]),
                                           std::abs(e[p - 2]), std::abs(s[k]), std::abs(e[k])});
            const double invSc = (scale > 0.0) ? (1.0 / scale) : 1.0;
            const double sp = s[p - 1] * invSc;
            const double spm1 = s[p - 2] * invSc;
            const double epm1 = e[p - 2] * invSc;
            const double sk = s[k] * invSc;
            const double ek = e[k] * invSc;
            const double b = ((spm1 + sp) * (spm1 - sp) + epm1 * epm1) * 0.5;
            const double c = (sp * epm1) * (sp * epm1);
            double shift = 0.0;
            if (b != 0.0 || c != 0.0) {
                shift = std::sqrt(b * b + c);
                if (b < 0.0) shift = -shift;
                shift = c / (b + shift);
            }
            double f = (sk + sp) * (sk - sp) + shift;
            double g = sk * ek;

            // Chase bulge from k to p - 2 with 100% contiguous row-major Givens updates on VT & UT!
            for (std::size_t j = k; j < p - 1; ++j) {
                double t = fastHypot(f, g);
                double cs = 1.0, sn = 0.0;
                if (t > 0.0) {
                    const double invT = 1.0 / t;
                    cs = f * invT;
                    sn = g * invT;
                }
                if (j != k) e[j - 1] = t;
                f = cs * s[j] + sn * e[j];
                e[j] = cs * e[j] - sn * s[j];
                g = sn * s[j + 1];
                s[j + 1] = cs * s[j + 1];

                double* __restrict vj = VT.data() + j * n;
                double* __restrict vj1 = VT.data() + (j + 1) * n;
                for (std::size_t i = 0; i < n; ++i) {
                    const double a0 = vj[i];
                    const double a1 = vj1[i];
                    vj[i] = cs * a0 + sn * a1;
                    vj1[i] = -sn * a0 + cs * a1;
                }

                t = fastHypot(f, g);
                cs = 1.0; sn = 0.0;
                if (t > 0.0) {
                    const double invT = 1.0 / t;
                    cs = f * invT;
                    sn = g * invT;
                }
                s[j] = t;
                f = cs * e[j] + sn * s[j + 1];
                s[j + 1] = -sn * e[j] + cs * s[j + 1];
                g = sn * e[j + 1];
                e[j + 1] = cs * e[j + 1];

                double* __restrict uj = UT.data() + j * m;
                double* __restrict uj1 = UT.data() + (j + 1) * m;
                for (std::size_t i = 0; i < m; ++i) {
                    const double a0 = uj[i];
                    const double a1 = uj1[i];
                    uj[i] = cs * a0 + sn * a1;
                    uj1[i] = -sn * a0 + cs * a1;
                }
            }
            e[p - 2] = f;
        } else {
            // kase == 4: converged singular value at p - 1; make non-negative
            if (s[p - 1] < 0.0) {
                s[p - 1] = -s[p - 1];
                double* __restrict vp = VT.data() + (p - 1) * n;
                for (std::size_t i = 0; i < n; ++i) vp[i] = -vp[i];
            }
            iter = 0;
            --p;
        }
    }

    // 5. Sort singular values descending and materialize Uout (m x m) and Vout (n x n)
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return s[a] > s[b];
    });

    sigma.resize(n);
    Uout = DenseMatrix(m, m, 0.0);
    Vout = DenseMatrix(n, n, 0.0);
    double* __restrict ud = Uout.data.data();
    double* __restrict vd = Vout.data.data();

    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t src = order[j];
        sigma[j] = s[src];
        const double* __restrict urow = UT.data() + src * m;
        for (std::size_t i = 0; i < m; ++i) ud[i * m + j] = urow[i];
        const double* __restrict vrow = VT.data() + src * n;
        for (std::size_t i = 0; i < n; ++i) vd[i * n + j] = vrow[i];
    }
    for (std::size_t j = n; j < m; ++j) {
        const double* __restrict urow = UT.data() + j * m;
        for (std::size_t i = 0; i < m; ++i) ud[i * m + j] = urow[i];
    }
}

} // namespace

SvdResult DenseLinAlg::svd(const DenseMatrix& A, double tol) {
    const bool transposed = (A.rows < A.cols);
    DenseMatrix W = transposed ? A.transpose() : A;
    const double scale = maxMagnitude(W);
    const std::size_t m = W.rows;
    const std::size_t n = W.cols;

    SvdResult res;
    if (m == 0 || n == 0 || scale == 0.0) {
        DenseMatrix U = DenseMatrix::identity(m);
        DenseMatrix V = DenseMatrix::identity(n);
        if (!transposed) {
            res.U = std::move(U);
            res.V = std::move(V);
        } else {
            res.U = std::move(V);
            res.V = std::move(U);
        }
        res.singularValues.assign(std::min(m, n), 0.0);
        res.rank = 0;
        return res;
    }

    const double invScale = 1.0 / scale;
    for (double& v : W.data) v *= invScale;

    DenseMatrix U, V;
    std::vector<double> Ssorted;

    if (m * 2 > n * 3 && n >= 16) {
        // Chan's R-SVD for tall matrices: QR precondition W = Q_qr * R, then Golub-Kahan on n x n R!
        DenseMatrix Q_qr, R_full;
        qrDecomposition(W, Q_qr, R_full);
        std::vector<double> Rtop(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(R_full.data.data() + i * n, n, Rtop.data() + i * n);
        }
        DenseMatrix Ur;
        golubKahanSvdCore(Rtop.data(), n, n, Ur, V, Ssorted);

        U = DenseMatrix(m, m, 0.0);
        DenseMatrix Qthin(m, n, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            std::copy_n(Q_qr.data.data() + i * m, n, Qthin.data.data() + i * n);
        }
        DenseMatrix Uthin = Qthin.matmul(Ur);
        for (std::size_t i = 0; i < m; ++i) {
            double* __restrict urow = U.data.data() + i * m;
            std::copy_n(Uthin.data.data() + i * n, n, urow);
            std::copy_n(Q_qr.data.data() + i * m + n, m - n, urow + n);
        }
    } else {
        golubKahanSvdCore(W.data.data(), m, n, U, V, Ssorted);
    }

    for (double& sv : Ssorted) sv *= scale;

    if (!transposed) {
        res.U = std::move(U);
        res.V = std::move(V);
    } else {
        res.U = std::move(V);
        res.V = std::move(U);
    }
    res.singularValues = std::move(Ssorted);
    const double sMax = res.singularValues.empty() ? 0.0 : res.singularValues.front();
    const double cutoff = tol * sMax;
    res.rank = 0;
    for (double sv : res.singularValues) {
        if (sv > cutoff) ++res.rank;
    }
    return res;
}

EigenSymmetricResult DenseLinAlg::jacobiEigen(const DenseMatrix& A, int maxSweeps) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("jacobiEigen requires a square matrix");
    }
    const std::size_t n = A.rows;
    EigenSymmetricResult res;
    res.eigenvectors = DenseMatrix::identity(n);
    if (n == 0) return res;
    if (n == 1) {
        if (!std::isfinite(A(0, 0))) throw std::invalid_argument("Expected finite matrix entries");
        res.eigenvalues = {A(0, 0)};
        return res;
    }

    // Symmetrize and find scale (validating finiteness)
    std::vector<double> M(n * n, 0.0);
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double aij = A(i, j);
            const double aji = A(j, i);
            if (!std::isfinite(aij) || !std::isfinite(aji)) {
                throw std::invalid_argument("Expected finite matrix entries");
            }
            const double v = 0.5 * (aij + aji);
            M[i * n + j] = v;
            scale = std::max(scale, std::abs(v));
        }
    }
    if (scale == 0.0) {
        res.eigenvalues.assign(n, 0.0);
        return res;
    }

    const double invScale = 1.0 / scale;
    for (double& v : M) v *= invScale;

    const double eps = std::numeric_limits<double>::epsilon();
    // Preserve exact maxSweeps <= 0 non-convergence contract for non-diagonal matrices
    if (maxSweeps <= 0) {
        double offMax = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                offMax = std::max(offMax, std::abs(M[i * n + j]));
            }
        }
        if (offMax > eps) {
            throw std::runtime_error("Jacobi eigensolver did not converge");
        }
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return M[a * n + a] > M[b * n + b];
        });
        res.eigenvalues.resize(n);
        res.eigenvectors = DenseMatrix(n, n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            res.eigenvalues[j] = M[order[j] * n + order[j]] * scale;
            res.eigenvectors(order[j], j) = 1.0;
        }
        return res;
    }

    // Householder tridiagonalization (EISPACK tred2) -> tridiagonal (d, e) + orthogonal matrix Z
    std::vector<double> d(n, 0.0);
    std::vector<double> e(n, 0.0);
    std::vector<double> p(n, 0.0);

    for (std::size_t i = n - 1; i > 0; --i) {
        const std::size_t l = i - 1;
        double h = 0.0;
        double rowScale = 0.0;
        double* __restrict rowI = M.data() + i * n;
        if (l > 0) {
            for (std::size_t k = 0; k <= l; ++k) rowScale += std::abs(rowI[k]);
            if (rowScale == 0.0) {
                e[i] = rowI[l];
            } else {
                const double invRowScale = 1.0 / rowScale;
                for (std::size_t k = 0; k <= l; ++k) {
                    rowI[k] *= invRowScale;
                    h += rowI[k] * rowI[k];
                }
                double f = rowI[l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = rowScale * g;
                h -= f * g;
                rowI[l] = f - g;
                const double invH = 1.0 / h;
                // Compute p[0..l] = (M[0..l, 0..l] * rowI[0..l]) / h using lower triangle contiguously!
                std::fill(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(i), 0.0);
                for (std::size_t j = 0; j <= l; ++j) {
                    const double* __restrict rowJ = M.data() + j * n;
                    const double vj = rowI[j];
                    double sum = 0.0;
                    for (std::size_t k = 0; k < j; ++k) {
                        const double mjk = rowJ[k];
                        sum += mjk * rowI[k];
                        p[k] += mjk * vj;
                    }
                    p[j] += sum + rowJ[j] * vj;
                }
                double dotVP = 0.0;
                for (std::size_t j = 0; j <= l; ++j) {
                    p[j] *= invH;
                    dotVP += rowI[j] * p[j];
                }
                const double hh = dotVP * (0.5 * invH);
                for (std::size_t j = 0; j <= l; ++j) {
                    p[j] -= hh * rowI[j];
                }
                // Symmetric rank-2 update of lower triangle of M[0..l, 0..l] (100% contiguous!)
                for (std::size_t j = 0; j <= l; ++j) {
                    double* __restrict rowJ = M.data() + j * n;
                    const double vj = rowI[j];
                    const double pj = p[j];
                    for (std::size_t k = 0; k <= j; ++k) {
                        rowJ[k] -= (vj * p[k] + pj * rowI[k]);
                    }
                }
            }
        } else {
            e[i] = rowI[l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal transformation into ZT (transposed: row k of ZT = column k of Z!)
    // Uses contiguous vi = M[i, 0..l-1] directly without strided column reads!
    std::vector<double> ZT(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t l = i;
        if (d[i] != 0.0) {
            const double* __restrict vi = M.data() + i * n;
            const double invDi = 1.0 / d[i];
            for (std::size_t j = 0; j < l; ++j) {
                double* __restrict zj = ZT.data() + j * n;
                double g = 0.0;
                for (std::size_t k = 0; k < l; ++k) g += vi[k] * zj[k];
                const double coeff = g * invDi;
                for (std::size_t k = 0; k < l; ++k) zj[k] -= coeff * vi[k];
            }
        }
        d[i] = M[i * n + i];
        ZT[i * n + i] = 1.0;
    }

    // Shift e left: e[i] = off-diagonal between i and i+1, e[n-1] = 0
    for (std::size_t i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    // Implicit QL algorithm with Wilkinson shifts (EISPACK tql2)
    const int iterLimit = std::max(30, maxSweeps);
    double f = 0.0;
    double tst1 = 0.0;
    for (std::size_t l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::abs(d[l]) + std::abs(e[l]));
        std::size_t m = l;
        while (m + 1 < n) {
            if (std::abs(e[m]) <= eps * tst1) break;
            ++m;
        }
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > iterLimit) {
                    throw std::runtime_error("Jacobi eigensolver did not converge");
                }
                double g = d[l];
                double pp = (d[l + 1] - g) / (2.0 * e[l]);
                double r = fastHypot(pp, 1.0);
                if (pp < 0.0) r = -r;
                d[l] = e[l] / (pp + r);
                d[l + 1] = e[l] * (pp + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (std::size_t i = l + 2; i < n; ++i) d[i] -= h;
                f += h;

                // Implicit QL transformation chasing bulge from m down to l
                pp = d[m];
                double c = 1.0, c2 = 1.0, c3 = 1.0;
                double el1 = e[l + 1];
                double s = 0.0, s2 = 0.0;
                for (std::size_t i = m; i-- > l;) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * pp;
                    r = fastHypot(pp, e[i]);
                    const double invR = 1.0 / r;
                    e[i + 1] = s * r;
                    s = e[i] * invR;
                    c = pp * invR;
                    pp = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);

                    // Contiguous row-major Givens update on rows i and i+1 of ZT!
                    double* __restrict zi = ZT.data() + i * n;
                    double* __restrict zi1 = ZT.data() + (i + 1) * n;
                    for (std::size_t k = 0; k < n; ++k) {
                        const double a0 = zi[k];
                        const double a1 = zi1[k];
                        zi1[k] = s * a0 + c * a1;
                        zi[k] = c * a0 - s * a1;
                    }
                }
                pp = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * pp;
                d[l] = c * pp;
            } while (std::abs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }

    // Sort eigenvalues descending and transpose eigenvectors back to column-major DenseMatrix
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return d[a] > d[b];
    });

    res.eigenvalues.resize(n);
    res.eigenvectors = DenseMatrix(n, n, 0.0);
    double* __restrict evd = res.eigenvectors.data.data();
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t src = order[j];
        res.eigenvalues[j] = d[src] * scale;
        const double* __restrict zrow = ZT.data() + src * n;
        for (std::size_t i = 0; i < n; ++i) {
            evd[i * n + j] = zrow[i];
        }
    }
    return res;
}

namespace {

// Row-major Householder Hessenberg reduction with optional backward accumulation of VT = U^T.
// When VT == nullptr (for eigenvalue-only francisQrEigen), skips orthogonal accumulation completely!
void hessenbergReductionFast(DenseMatrix& H, std::vector<double>* VT) {
    const std::size_t n = H.rows;
    if (VT) {
        VT->assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) (*VT)[i * n + i] = 1.0;
    }
    if (n <= 2) return;

    double* __restrict hd = H.data.data();
    std::vector<double> ort(n, 0.0);
    std::vector<double> work(n, 0.0);
    // Store reflectors & invH only if VT is requested (backward accumulation touches half the matrix!)
    std::vector<double> Vstore;
    std::vector<double> invHStore;
    if (VT) {
        Vstore.assign(n * n, 0.0);
        invHStore.assign(n, 0.0);
    }

    for (std::size_t m = 1; m + 1 < n; ++m) {
        double scale = 0.0;
        for (std::size_t i = m; i < n; ++i) {
            scale += std::abs(hd[i * n + (m - 1)]);
        }
        if (scale == 0.0) continue;

        const double invScale = 1.0 / scale;
        double h = 0.0;
        for (std::size_t i = m; i < n; ++i) {
            const double v = hd[i * n + (m - 1)] * invScale;
            ort[i] = v;
            h += v * v;
        }
        double g = std::sqrt(h);
        if (ort[m] > 0.0) g = -g;
        h -= ort[m] * g;
        ort[m] -= g;
        const double invH = 1.0 / h;

        if (VT) {
            double* dst = Vstore.data() + m * n;
            for (std::size_t i = m; i < n; ++i) dst[i] = ort[i];
            invHStore[m] = invH;
        }

        // 1. Contiguous row-major left-apply: H[m..n, m..n] -= invH * ort * (ort^T * H[m..n, m..n])
        std::fill(work.begin() + static_cast<std::ptrdiff_t>(m), work.end(), 0.0);
        for (std::size_t i = m; i < n; ++i) {
            const double oi = ort[i];
            const double* __restrict hi = hd + i * n;
            for (std::size_t j = m; j < n; ++j) work[j] += oi * hi[j];
        }
        for (std::size_t i = m; i < n; ++i) {
            const double coeff = ort[i] * invH;
            double* __restrict hi = hd + i * n;
            for (std::size_t j = m; j < n; ++j) hi[j] -= coeff * work[j];
        }

        // 2. Contiguous row-major right-apply: H[0..n, m..n] -= (H[0..n, m..n] * ort * invH) * ort^T
        for (std::size_t i = 0; i < n; ++i) {
            double* __restrict hi = hd + i * n;
            double f = 0.0;
            for (std::size_t j = m; j < n; ++j) f += hi[j] * ort[j];
            f *= invH;
            for (std::size_t j = m; j < n; ++j) hi[j] -= f * ort[j];
        }

        hd[m * n + (m - 1)] = scale * g;
        for (std::size_t i2 = m + 1; i2 < n; ++i2) hd[i2 * n + (m - 1)] = 0.0;
    }

    // 3. Backward accumulation of VT = U^T = H_{n-2} ... H_1 (contiguous rows r >= m only!)
    if (VT) {
        double* __restrict vtd = VT->data();
        for (std::size_t m = n - 1; m-- > 1;) {
            const double invH = invHStore[m];
            if (invH == 0.0) continue;
            const double* __restrict vm = Vstore.data() + m * n;
            for (std::size_t r = m; r < n; ++r) {
                double* __restrict vr = vtd + r * n;
                double f = 0.0;
                for (std::size_t j = m; j < n; ++j) f += vr[j] * vm[j];
                f *= invH;
                for (std::size_t j = m; j < n; ++j) vr[j] -= f * vm[j];
            }
        }
    }
}

void francisQrCore(const DenseMatrix& A, int maxIter, bool computeVectors,
                   DenseMatrix& H, std::vector<double>* VT,
                   std::vector<std::complex<double>>& eigenvalues) {
    const std::size_t nn = A.rows;
    if (nn == 0) {
        H = DenseMatrix(0, 0);
        if (VT) VT->clear();
        eigenvalues.clear();
        return;
    }
    if (nn == 1) {
        H = A;
        if (VT) *VT = {1.0};
        eigenvalues = {{A(0, 0), 0.0}};
        return;
    }

    H = A;
    hessenbergReductionFast(H, computeVectors ? VT : nullptr);

    double* __restrict hd = H.data.data();
    double* __restrict vtd = (computeVectors && VT) ? VT->data() : nullptr;

    int n = static_cast<int>(nn) - 1;
    const double eps = std::numeric_limits<double>::epsilon();
    double norm = 0.0;
    for (std::size_t i = 0; i < nn; ++i) {
        const double* __restrict hi = hd + i * nn;
        for (std::size_t j = (i > 0 ? i - 1 : 0); j < nn; ++j) {
            norm += std::abs(hi[j]);
        }
    }

    double exshift = 0.0;
    double p = 0, q = 0, r = 0, s = 0, z = 0;
    int iter = 0;

    while (n >= 0) {
        int l = n;
        while (l > 0) {
            double tst = std::abs(hd[(l - 1) * nn + (l - 1)]) + std::abs(hd[l * nn + l]);
            if (tst == 0.0) tst = norm;
            if (std::abs(hd[l * nn + (l - 1)]) <= eps * tst) {
                hd[l * nn + (l - 1)] = 0.0;
                break;
            }
            --l;
        }

        if (l == n) {
            hd[n * nn + n] += exshift;
            --n;
            iter = 0;
        } else if (l == n - 1) {
            double w = hd[n * nn + (n - 1)] * hd[(n - 1) * nn + n];
            double pp = (hd[(n - 1) * nn + (n - 1)] - hd[n * nn + n]) * 0.5;
            double pp2 = pp * pp + w;
            double zz = std::sqrt(std::abs(pp2));
            hd[n * nn + n] += exshift;
            hd[(n - 1) * nn + (n - 1)] += exshift;

            if (pp2 >= 0.0) {
                zz = pp + ((pp >= 0.0) ? zz : -zz);
                double xx = hd[n * nn + (n - 1)];
                double ss = std::abs(xx) + std::abs(zz);
                if (ss > 0.0) {
                    const double invSS = 1.0 / ss;
                    double cp = xx * invSS;
                    double qp = zz * invSS;
                    double rr = std::sqrt(cp * cp + qp * qp);
                    if (rr > 0.0) {
                        const double invRR = 1.0 / rr;
                        cp *= invRR;
                        qp *= invRR;
                        const int jLim2 = vtd ? static_cast<int>(nn) : (n + 1);
                        const int iStart2 = vtd ? 0 : l;
                        double* __restrict hnm1 = hd + static_cast<std::size_t>(n - 1) * nn;
                        double* __restrict hn = hd + static_cast<std::size_t>(n) * nn;
                        for (int j = n - 1; j < jLim2; ++j) {
                            const double tt = hnm1[j];
                            const double hnj = hn[j];
                            hnm1[j] = qp * tt + cp * hnj;
                            hn[j] = qp * hnj - cp * tt;
                        }
                        for (int i = iStart2; i <= n; ++i) {
                            double* __restrict hi = hd + static_cast<std::size_t>(i) * nn;
                            const double tt = hi[n - 1];
                            const double hin = hi[n];
                            hi[n - 1] = qp * tt + cp * hin;
                            hi[n] = qp * hin - cp * tt;
                        }
                        if (vtd) {
                            // Contiguous row-major Givens update on VT[n-1] and VT[n]!
                            double* __restrict vnm1 = vtd + static_cast<std::size_t>(n - 1) * nn;
                            double* __restrict vn = vtd + static_cast<std::size_t>(n) * nn;
                            for (std::size_t i = 0; i < nn; ++i) {
                                const double tt = vnm1[i];
                                const double vni = vn[i];
                                vnm1[i] = qp * tt + cp * vni;
                                vn[i] = qp * vni - cp * tt;
                            }
                        }
                    }
                }
                hd[n * nn + (n - 1)] = 0.0;
            }
            n -= 2;
            iter = 0;
        } else {
            double x = hd[n * nn + n];
            double y = 0.0;
            double w = 0.0;
            if (l < n) {
                y = hd[(n - 1) * nn + (n - 1)];
                w = hd[n * nn + (n - 1)] * hd[(n - 1) * nn + n];
            }
            if (iter == 10) {
                exshift += x;
                for (int i = 0; i <= n; ++i) hd[i * nn + i] -= x;
                s = std::abs(hd[n * nn + (n - 1)]) + std::abs(hd[(n - 1) * nn + (n - 2)]);
                x = y = 0.75 * s;
                w = -0.4375 * s * s;
            }
            if (iter == 30) {
                s = (y - x) * 0.5;
                s = s * s + w;
                if (s > 0.0) {
                    s = std::sqrt(s);
                    if (y < x) s = -s;
                    s = x - w / ((y - x) * 0.5 + s);
                    for (int i = 0; i <= n; ++i) hd[i * nn + i] -= s;
                    exshift += s;
                    x = y = w = 0.964;
                }
            }
            ++iter;
            if (iter > maxIter) throw std::runtime_error("Francis QR did not converge");

            int m = n - 2;
            while (m >= l) {
                const double hm1m = hd[(m + 1) * nn + m];
                if (std::abs(hm1m) == 0.0) {
                    p = 1.0; q = 0.0; r = 0.0;
                    break;
                }
                z = hd[m * nn + m];
                r = x - z;
                s = y - z;
                p = (r * s - w) / hm1m + hd[m * nn + (m + 1)];
                q = hd[(m + 1) * nn + (m + 1)] - z - r - s;
                r = hd[(m + 2) * nn + (m + 1)];
                s = std::abs(p) + std::abs(q) + std::abs(r);
                if (s == 0.0) {
                    p = 1.0; q = 0.0; r = 0.0;
                    break;
                }
                const double invS = 1.0 / s;
                p *= invS; q *= invS; r *= invS;
                if (m == l) break;
                if (std::abs(hd[m * nn + (m - 1)]) * (std::abs(q) + std::abs(r)) <
                    eps * (std::abs(p) * (std::abs(hd[(m - 1) * nn + (m - 1)]) + std::abs(z) + std::abs(hd[(m + 1) * nn + (m + 1)])))) {
                    break;
                }
                --m;
            }

            for (int i = m + 2; i <= n; ++i) {
                hd[i * nn + (i - 2)] = 0.0;
                if (i > m + 2) hd[i * nn + (i - 3)] = 0.0;
            }

            // Double QR step involving rows l:n and columns m:n
            for (int k = m; k <= n - 1; ++k) {
                const bool notlast = (k != n - 1);
                if (k != m) {
                    p = hd[k * nn + (k - 1)];
                    q = hd[(k + 1) * nn + (k - 1)];
                    r = notlast ? hd[(k + 2) * nn + (k - 1)] : 0.0;
                    x = std::abs(p) + std::abs(q) + std::abs(r);
                    if (x == 0.0) continue;
                    const double invX = 1.0 / x;
                    p *= invX; q *= invX; r *= invX;
                }
                s = std::sqrt(p * p + q * q + r * r);
                if (p < 0.0) s = -s;
                if (s != 0.0) {
                    if (k != m) hd[k * nn + (k - 1)] = -s * x;
                    else if (l != m) hd[k * nn + (k - 1)] = -hd[k * nn + (k - 1)];
                    p += s;
                    const double invS = 1.0 / s;
                    const double invP = 1.0 / p;
                    x = p * invS;
                    y = q * invS;
                    z = r * invS;
                    q *= invP;
                    r *= invP;

                    // When computing eigenvalues only (!vtd), updates only touch the active [l..n] block!
                    const int jLim = vtd ? static_cast<int>(nn) : (n + 1);
                    const int iStart = vtd ? 0 : l;
                    const int iEnd = std::min(n, k + 3);
                    double* __restrict hk = hd + static_cast<std::size_t>(k) * nn;
                    double* __restrict hk1 = hd + static_cast<std::size_t>(k + 1) * nn;

                    if (notlast) {
                        double* __restrict hk2 = hd + static_cast<std::size_t>(k + 2) * nn;
                        for (int j = k; j < jLim; ++j) {
                            const double val = hk[j] + q * hk1[j] + r * hk2[j];
                            hk[j] -= val * x;
                            hk1[j] -= val * y;
                            hk2[j] -= val * z;
                        }
                        for (int i = iStart; i <= iEnd; ++i) {
                            double* __restrict hi = hd + static_cast<std::size_t>(i) * nn;
                            const double val = x * hi[k] + y * hi[k + 1] + z * hi[k + 2];
                            hi[k] -= val;
                            hi[k + 1] -= val * q;
                            hi[k + 2] -= val * r;
                        }
                        if (vtd) {
                            double* __restrict vk = vtd + static_cast<std::size_t>(k) * nn;
                            double* __restrict vk1 = vtd + static_cast<std::size_t>(k + 1) * nn;
                            double* __restrict vk2 = vtd + static_cast<std::size_t>(k + 2) * nn;
                            for (std::size_t i = 0; i < nn; ++i) {
                                const double val = x * vk[i] + y * vk1[i] + z * vk2[i];
                                vk[i] -= val;
                                vk1[i] -= val * q;
                                vk2[i] -= val * r;
                            }
                        }
                    } else {
                        for (int j = k; j < jLim; ++j) {
                            const double val = hk[j] + q * hk1[j];
                            hk[j] -= val * x;
                            hk1[j] -= val * y;
                        }
                        for (int i = iStart; i <= iEnd; ++i) {
                            double* __restrict hi = hd + static_cast<std::size_t>(i) * nn;
                            const double val = x * hi[k] + y * hi[k + 1];
                            hi[k] -= val;
                            hi[k + 1] -= val * q;
                        }
                        if (vtd) {
                            double* __restrict vk = vtd + static_cast<std::size_t>(k) * nn;
                            double* __restrict vk1 = vtd + static_cast<std::size_t>(k + 1) * nn;
                            for (std::size_t i = 0; i < nn; ++i) {
                                const double val = x * vk[i] + y * vk1[i];
                                vk[i] -= val;
                                vk1[i] -= val * q;
                            }
                        }
                    }
                }
            }
        }
    }

    // Extract eigenvalues directly from quasi-upper-triangular Schur form H
    eigenvalues.clear();
    eigenvalues.reserve(nn);
    std::size_t i = 0;
    while (i < nn) {
        if (i + 1 < nn && std::abs(hd[(i + 1) * nn + i]) > 0.0) {
            const double a = hd[i * nn + i];
            const double b = hd[i * nn + (i + 1)];
            const double c = hd[(i + 1) * nn + i];
            const double d = hd[(i + 1) * nn + (i + 1)];
            const double tr = 0.5 * (a + d);
            const double disc = 0.25 * (a - d) * (a - d) + b * c;
            if (disc >= 0.0) {
                const double sd = std::sqrt(disc);
                eigenvalues.emplace_back(tr + sd, 0.0);
                eigenvalues.emplace_back(tr - sd, 0.0);
            } else {
                const double sd = std::sqrt(-disc);
                eigenvalues.emplace_back(tr, sd);
                eigenvalues.emplace_back(tr, -sd);
            }
            i += 2;
        } else {
            eigenvalues.emplace_back(hd[i * nn + i], 0.0);
            ++i;
        }
    }

    for (std::size_t rIdx = 2; rIdx < nn; ++rIdx) {
        double* __restrict hr = hd + rIdx * nn;
        for (std::size_t cIdx = 0; cIdx + 1 < rIdx; ++cIdx) hr[cIdx] = 0.0;
    }
}

// Inline stack-only 2x2 and 4x4 partial-pivoted linear solvers for Bartels-Stewart blocks
inline void solveTiny2x2(double a00, double a01, double a10, double a11,
                         double b0, double b1, double& x0, double& x1) {
    constexpr double kTol = std::numeric_limits<double>::epsilon();
    const double s0 = std::max(std::abs(a00), std::abs(a01));
    const double s1 = std::max(std::abs(a10), std::abs(a11));
    if (s0 == 0.0 || s1 == 0.0) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
    a00 /= s0; a01 /= s0; b0 /= s0;
    a10 /= s1; a11 /= s1; b1 /= s1;
    if (std::abs(a10) > std::abs(a00)) {
        std::swap(a00, a10); std::swap(a01, a11); std::swap(b0, b1);
    }
    if (std::abs(a00) <= kTol) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
    const double f = a10 / a00;
    const double u11 = a11 - f * a01;
    if (std::abs(u11) <= kTol) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
    x1 = (b1 - f * b0) / u11;
    x0 = (b0 - a01 * x1) / a00;
}

inline void solveTiny4x4(double A[16], double b[4], double x[4]) {
    constexpr double kTol = std::numeric_limits<double>::epsilon();
    for (int i = 0; i < 4; ++i) {
        double sc = std::max({std::abs(A[i * 4 + 0]), std::abs(A[i * 4 + 1]),
                              std::abs(A[i * 4 + 2]), std::abs(A[i * 4 + 3])});
        if (sc == 0.0 || !std::isfinite(sc)) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
        const double invS = 1.0 / sc;
        for (int j = 0; j < 4; ++j) A[i * 4 + j] *= invS;
        b[i] *= invS;
    }
    for (int k = 0; k < 4; ++k) {
        int maxR = k;
        double maxV = std::abs(A[k * 4 + k]);
        for (int i = k + 1; i < 4; ++i) {
            const double v = std::abs(A[i * 4 + k]);
            if (v > maxV) { maxV = v; maxR = i; }
        }
        if (maxV <= kTol) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
        if (maxR != k) {
            for (int j = k; j < 4; ++j) std::swap(A[k * 4 + j], A[maxR * 4 + j]);
            std::swap(b[k], b[maxR]);
        }
        const double invP = 1.0 / A[k * 4 + k];
        for (int i = k + 1; i < 4; ++i) {
            const double f = A[i * 4 + k] * invP;
            for (int j = k + 1; j < 4; ++j) A[i * 4 + j] -= f * A[k * 4 + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = 3; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < 4; ++j) s -= A[i * 4 + j] * x[j];
        if (std::abs(A[i * 4 + i]) <= kTol) throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
        x[i] = s / A[i * 4 + i];
    }
}

} // namespace

RealSchurResult DenseLinAlg::francisQrSchur(const DenseMatrix& A, int maxIter) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("francisQrSchur requires a square matrix");
    }
    RealSchurResult res;
    const std::size_t nn = A.rows;
    if (nn == 0) return res;
    std::vector<double> VT;
    francisQrCore(A, maxIter, true, res.T, &VT, res.eigenvalues);
    res.U = DenseMatrix(nn, nn, 0.0);
    double* __restrict ud = res.U.data.data();
    for (std::size_t j = 0; j < nn; ++j) {
        const double* __restrict vrow = VT.data() + j * nn;
        for (std::size_t i = 0; i < nn; ++i) ud[i * nn + j] = vrow[i];
    }
    return res;
}

std::vector<std::complex<double>> DenseLinAlg::francisQrEigen(const DenseMatrix& A) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("francisQrSchur requires a square matrix");
    }
    DenseMatrix T;
    std::vector<std::complex<double>> eigs;
    francisQrCore(A, 300, false, T, nullptr, eigs);
    return eigs;
}

DenseMatrix DenseLinAlg::solveLyapunov(const DenseMatrix& A, const DenseMatrix& Q) {
    if (A.rows != A.cols || Q.rows != Q.cols || A.rows != Q.rows) {
        throw std::invalid_argument("solveLyapunov requires square A and Q of equal dimension");
    }
    const std::size_t n = A.rows;
    if (n == 0) return DenseMatrix(0, 0);
    if (n == 1) {
        const double denom = 2.0 * A(0, 0);
        if (denom == 0.0) {
            throw std::runtime_error("solveLyapunov singular 1x1 system");
        }
        return DenseMatrix(1, 1, -Q(0, 0) / denom);
    }

    // Solve A * X + X * A^T + Q = 0 via Bartels-Stewart:
    // Real Schur A = U * T * U^T -> T * Y + Y * T^T = -C, where C = U^T * Q * U, X = U * Y * U^T.
    DenseMatrix T;
    std::vector<double> VT;
    std::vector<std::complex<double>> eigs;
    francisQrCore(A, 300, true, T, &VT, eigs);

    DenseMatrix UT(n, n, 0.0);
    UT.data = std::move(VT);
    const DenseMatrix U = UT.transpose();
    DenseMatrix tmp(n, n, 0.0);
    DenseMatrix C(n, n, 0.0);
    gemmAccum(n, n, n, 1.0, UT.data.data(), n, Q.data.data(), n, tmp.data.data(), n);
    gemmAccum(n, n, n, 1.0, tmp.data.data(), n, U.data.data(), n, C.data.data(), n);

    // Block partition of quasi-upper-triangular T: 1x1 and 2x2 diagonal blocks
    std::vector<std::pair<std::size_t, std::size_t>> blocks;
    blocks.reserve(n);
    const double* __restrict td = T.data.data();
    {
        std::size_t i = 0;
        while (i < n) {
            if (i + 1 < n && std::abs(td[(i + 1) * n + i]) > 0.0) {
                blocks.emplace_back(i, 2);
                i += 2;
            } else {
                blocks.emplace_back(i, 1);
                ++i;
            }
        }
    }

    DenseMatrix Y(n, n, 0.0);
    double* __restrict yd = Y.data.data();
    const double* __restrict cd = C.data.data();
    constexpr double kTol = std::numeric_limits<double>::epsilon();

    // Precompute S_row[a][j] = sum_{k >= i0 + szI} T(i0+a, k) * Y(k, j) via contiguous row-major AXPY
    // once per row-block bi, turning strided per-(bi,bj) dot products into one vectorized pass!
    std::vector<double> sRow0(n, 0.0);
    std::vector<double> sRow1(n, 0.0);

    const std::size_t nb = blocks.size();
    for (std::size_t bi = nb; bi-- > 0;) {
        const auto [i0, szI] = blocks[bi];
        const std::size_t kStart = i0 + szI;
        // Precompute sRow[a][j] = sum_{k >= kStart} T(i0+a, k) * Y(k, j) for j >= kStart (strictly off-diagonal blocks bj > bi).
        if (kStart < n) {
            if (szI == 1) {
                const double* __restrict ti = td + i0 * n;
                std::fill(sRow0.begin() + static_cast<std::ptrdiff_t>(kStart), sRow0.end(), 0.0);
                for (std::size_t k = kStart; k < n; ++k) {
                    const double tik = ti[k];
                    if (tik == 0.0) continue;
                    const double* __restrict yk = yd + k * n;
                    for (std::size_t j = kStart; j < n; ++j) sRow0[j] += tik * yk[j];
                }
            } else {
                const double* __restrict ti0 = td + i0 * n;
                const double* __restrict ti1 = td + (i0 + 1) * n;
                std::fill(sRow0.begin() + static_cast<std::ptrdiff_t>(kStart), sRow0.end(), 0.0);
                std::fill(sRow1.begin() + static_cast<std::ptrdiff_t>(kStart), sRow1.end(), 0.0);
                for (std::size_t k = kStart; k < n; ++k) {
                    const double t0k = ti0[k];
                    const double t1k = ti1[k];
                    const double* __restrict yk = yd + k * n;
                    for (std::size_t j = kStart; j < n; ++j) {
                        const double ykj = yk[j];
                        sRow0[j] += t0k * ykj;
                        sRow1[j] += t1k * ykj;
                    }
                }
            }
        }

        // 1. Off-diagonal blocks bj = nb-1 down to bi+1 (using precomputed sRow)
        for (std::size_t bj = nb; bj-- > bi + 1;) {
            const auto [j0, szJ] = blocks[bj];
            if (szI == 1 && szJ == 1) {
                const double* __restrict ti = td + i0 * n;
                const double* __restrict tj = td + j0 * n;
                const double* __restrict yi = yd + i0 * n;
                double rVal = -cd[i0 * n + j0] - sRow0[j0];
                for (std::size_t l = j0 + 1; l < n; ++l) rVal -= yi[l] * tj[l];
                const double denom = ti[i0] + tj[j0];
                if (std::abs(denom) <= kTol) {
                    throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
                }
                const double val = rVal / denom;
                yd[i0 * n + j0] = val;
                yd[j0 * n + i0] = val;
            } else if (szI == 1 && szJ == 2) {
                const double* __restrict ti = td + i0 * n;
                const double* __restrict tj0 = td + j0 * n;
                const double* __restrict tj1 = td + (j0 + 1) * n;
                const double* __restrict yi = yd + i0 * n;
                double r0 = -cd[i0 * n + j0] - sRow0[j0];
                double r1 = -cd[i0 * n + j0 + 1] - sRow0[j0 + 1];
                for (std::size_t l = j0 + 2; l < n; ++l) {
                    const double yil = yi[l];
                    r0 -= yil * tj0[l];
                    r1 -= yil * tj1[l];
                }
                const double tii = ti[i0];
                double x0, x1;
                solveTiny2x2(tii + tj0[j0], tj0[j0 + 1],
                             tj1[j0], tii + tj1[j0 + 1],
                             r0, r1, x0, x1);
                yd[i0 * n + j0] = x0;
                yd[i0 * n + j0 + 1] = x1;
                yd[j0 * n + i0] = x0;
                yd[(j0 + 1) * n + i0] = x1;
            } else if (szI == 2 && szJ == 1) {
                const double* __restrict ti0 = td + i0 * n;
                const double* __restrict ti1 = td + (i0 + 1) * n;
                const double* __restrict tj = td + j0 * n;
                const double* __restrict yi0 = yd + i0 * n;
                const double* __restrict yi1 = yd + (i0 + 1) * n;
                double r0 = -cd[i0 * n + j0] - sRow0[j0];
                double r1 = -cd[(i0 + 1) * n + j0] - sRow1[j0];
                for (std::size_t l = j0 + 1; l < n; ++l) {
                    const double tjl = tj[l];
                    r0 -= yi0[l] * tjl;
                    r1 -= yi1[l] * tjl;
                }
                const double tjj = tj[j0];
                double x0, x1;
                solveTiny2x2(ti0[i0] + tjj, ti0[i0 + 1],
                             ti1[i0], ti1[i0 + 1] + tjj,
                             r0, r1, x0, x1);
                yd[i0 * n + j0] = x0;
                yd[(i0 + 1) * n + j0] = x1;
                yd[j0 * n + i0] = x0;
                yd[j0 * n + i0 + 1] = x1;
            } else {
                double sys[16] = {};
                double rhs[4] = {};
                for (std::size_t a = 0; a < 2; ++a) {
                    const double* __restrict tia = td + (i0 + a) * n;
                    const double* __restrict yia = yd + (i0 + a) * n;
                    const double* __restrict sra = (a == 0) ? sRow0.data() : sRow1.data();
                    for (std::size_t b = 0; b < 2; ++b) {
                        const std::size_t row = a * 2 + b;
                        const double* __restrict tjb = td + (j0 + b) * n;
                        double rVal = -cd[(i0 + a) * n + (j0 + b)] - sra[j0 + b];
                        for (std::size_t l = j0 + 2; l < n; ++l) rVal -= yia[l] * tjb[l];
                        rhs[row] = rVal;
                        for (std::size_t ka = 0; ka < 2; ++ka) {
                            sys[row * 4 + (ka * 2 + b)] += tia[i0 + ka];
                        }
                        for (std::size_t kb = 0; kb < 2; ++kb) {
                            sys[row * 4 + (a * 2 + kb)] += tjb[j0 + kb];
                        }
                    }
                }
                double sol[4];
                solveTiny4x4(sys, rhs, sol);
                for (std::size_t a = 0; a < 2; ++a) {
                    for (std::size_t b = 0; b < 2; ++b) {
                        const double val = sol[a * 2 + b];
                        yd[(i0 + a) * n + (j0 + b)] = val;
                        yd[(j0 + b) * n + (i0 + a)] = val;
                    }
                }
            }
        }

        // 2. Diagonal block bj == bi (Y[i0.., kStart..n] was just filled above!)
        if (szI == 1) {
            const double* __restrict ti = td + i0 * n;
            const double* __restrict yi = yd + i0 * n;
            double dot = 0.0;
            for (std::size_t k = kStart; k < n; ++k) dot += ti[k] * yi[k];
            const double denom = 2.0 * ti[i0];
            if (std::abs(denom) <= kTol) {
                throw std::runtime_error("DenseLinAlg::solveLU singular or invalid matrix");
            }
            yd[i0 * n + i0] = (-cd[i0 * n + i0] - 2.0 * dot) / denom;
        } else {
            double sys[16] = {};
            double rhs[4] = {};
            for (std::size_t a = 0; a < 2; ++a) {
                const double* __restrict tia = td + (i0 + a) * n;
                const double* __restrict yia = yd + (i0 + a) * n;
                for (std::size_t b = 0; b < 2; ++b) {
                    const std::size_t row = a * 2 + b;
                    const double* __restrict tib = td + (i0 + b) * n;
                    const double* __restrict yib = yd + (i0 + b) * n;
                    double rVal = -cd[(i0 + a) * n + (i0 + b)];
                    for (std::size_t k = kStart; k < n; ++k) {
                        rVal -= tia[k] * yib[k] + yia[k] * tib[k];
                    }
                    rhs[row] = rVal;
                    for (std::size_t ka = 0; ka < 2; ++ka) {
                        sys[row * 4 + (ka * 2 + b)] += tia[i0 + ka];
                    }
                    for (std::size_t kb = 0; kb < 2; ++kb) {
                        sys[row * 4 + (a * 2 + kb)] += tib[i0 + kb];
                    }
                }
            }
            double sol[4];
            solveTiny4x4(sys, rhs, sol);
            for (std::size_t a = 0; a < 2; ++a) {
                for (std::size_t b = 0; b < 2; ++b) {
                    yd[(i0 + a) * n + (i0 + b)] = sol[a * 2 + b];
                }
            }
        }
    }

    std::fill(tmp.data.begin(), tmp.data.end(), 0.0);
    DenseMatrix X(n, n, 0.0);
    gemmAccum(n, n, n, 1.0, U.data.data(), n, Y.data.data(), n, tmp.data.data(), n);
    gemmAccum(n, n, n, 1.0, tmp.data.data(), n, UT.data.data(), n, X.data.data(), n);
    double* __restrict xd = X.data.data();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double sym = 0.5 * (xd[i * n + j] + xd[j * n + i]);
            xd[i * n + j] = sym;
            xd[j * n + i] = sym;
        }
    }
    return X;
}

namespace {

double logGamma(double x) {
    return std::lgamma(x);
}

// Regularized lower incomplete gamma P(a, x)
double gammap(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 200; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-14) break;
        }
        return sum * std::exp(-x + a * std::log(x) - logGamma(a));
    } else {
        double b = x + 1.0 - a;
        double c = 1.0 / 1e-30;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 200; ++i) {
            const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::abs(d) < 1e-30) d = 1e-30;
            c = b + an / c;
            if (std::abs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d;
            const double del = d * c;
            h *= del;
            if (std::abs(del - 1.0) < 1e-14) break;
        }
        return 1.0 - std::exp(-x + a * std::log(x) - logGamma(a)) * h;
    }
}

} // namespace

double DenseLinAlg::chi2Quantile(double p, int df) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    if (df <= 0) return 0.0;

    const double a = 0.5 * static_cast<double>(df);
    double lo = 0.0;
    double hi = std::max(10.0, 2.0 * static_cast<double>(df) + 40.0);
    while (gammap(a, 0.5 * hi) < p) {
        hi *= 2.0;
    }
    for (int iter = 0; iter < 80; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (gammap(a, 0.5 * mid) < p) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

} // namespace bng::analysis

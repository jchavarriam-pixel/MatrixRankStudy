"""Rook elimination. DSWAP, DGER for real double-precision matrices."""

import numpy as np
from scipy.linalg.blas import dger, dscal, dswap
from rank_elimination import elimination_rank_rook
from rank_kernels import EPS, amax


def _rook_pivot(LU, k):
    """Locate a rook pivot for the standalone factorization helper."""
    j = k

    for _ in range(LU.shape[0] + LU.shape[1]):
        i = k + np.argmax(np.abs(LU[k:, j]))
        next_j = k + np.argmax(np.abs(LU[i, k:]))

        if next_j == j:
            return i, j

        j = next_j


    i, j = np.unravel_index(
        np.argmax(np.abs(LU[k:, k:])), LU[k:, k:].shape
    )
    return i + k, j + k


def fast_lu_factor_rook(Z, tolerance):
    """Legacy factor-returning helper. The measured M8 uses compact elimination instead."""
    LU = np.array(Z, dtype=np.float64, order="F", copy=True)
    rows, columns = LU.shape
    data = LU.ravel(order="F")
    rank = 0

    for k in range(min(LU.shape)):
        i, j = _rook_pivot(LU, k)

        if abs(LU[i, j]) <= tolerance:
            i, j = np.unravel_index(np.argmax(np.abs(LU[k:, k:])), LU[k:, k:].shape)
            i, j = i + k, j + k
            if abs(LU[i, j]) <= tolerance:
                break

        # Replay zero-based GETRF row interchanges on the trailing columns.
        if i != k:
            dswap(data, data, n=columns, offx=k, incx=rows,
                  offy=i, incy=rows)
        if j != k:
            dswap(data, data, n=rows, offx=k * rows,
                  offy=j * rows)

        if k + 1 < rows:
            dscal(1 / LU[k, k], data, n=rows - k - 1,
                  offx=k * rows + k + 1)
            if k + 1 < columns:
                LU[k + 1 :, k + 1 :] = dger(
                    -1, LU[k + 1 :, k], LU[k, k + 1 :],
                    a=LU[k + 1 :, k + 1 :], overwrite_a=True
                )
        rank += 1

    return LU, rank


def ranklu_rook(Z):
    """M8. Alternate column and row maxima. Check the global maximum before stopping on a small pivot."""
    A = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z,
                 dtype=np.float64, order="F", copy=True)
    return elimination_rank_rook(A, EPS * max(A.shape) * amax(A))

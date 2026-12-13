"""Gaussian mixing and LU. DGEMM, DGETRF for real double-precision matrices."""

import numpy as np
from rank_kernels import EPS, amax
from functools import lru_cache
from scipy.linalg.blas import dgemm
from scipy.linalg.lapack import dgetrf


@lru_cache(maxsize=8)
def _mixing_matrix(rows, columns):
    """Cache the seeded standard normal matrix in column-major order."""
    return np.asfortranarray(
        np.random.default_rng(0).standard_normal((columns, rows))
    )


def ranklu_randomized(Z):
    """M7. Mix the wide matrix with a cached Gaussian map and threshold the square LU using the original maximum dimension."""
    Z = np.asarray(Z)
    if Z.shape[0] > Z.shape[1]:
        Z = Z.T

    A = np.asfortranarray(Z, dtype=np.float64)
    B = dgemm(1.0, A, _mixing_matrix(*A.shape))
    tolerance = EPS * max(A.shape) * amax(B)
    LU, _, _ = dgetrf(B, overwrite_a=True)
    return int(np.count_nonzero(np.abs(LU.diagonal()) > tolerance))


def ranklu_randomized_qr(Z):
    """M16. Accept M7 only at full rank. Otherwise apply M10 to the original input."""
    from rankqr_lapack import rankqr_lapack
    r = ranklu_randomized(Z)
    return r if r == min(Z.shape) else rankqr_lapack(Z)

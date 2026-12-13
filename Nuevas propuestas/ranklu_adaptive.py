"""LU with rook fallback. DGETRF, DSWAP, DGER for real double-precision matrices."""
import numpy as np
from scipy.linalg.lapack import dgetrf
from rank_elimination import elimination_rank, elimination_rank_rook
from rank_kernels import EPS, amax


def ranklu_adaptive(Z):
    """M5. Accept a full LU count or restore the input and restart with rook elimination."""
    Z = Z.T if Z.shape[0] > Z.shape[1] else Z
    A = np.array(Z, dtype=np.float64, order='F', copy=True)
    tolerance = EPS * max(A.shape) * amax(A)
    LU, _, _ = dgetrf(A, overwrite_a=True)
    rank = int(np.count_nonzero(np.abs(LU.diagonal()) > tolerance))
    if rank == min(A.shape):
        return rank
    np.copyto(A, Z)
    return elimination_rank_rook(A, tolerance)


def ranklu_adaptive_complete(Z):
    """M20. Return the full GETRF count or restore the input before applying complete elimination."""
    Z = Z.T if Z.shape[0] > Z.shape[1] else Z
    A = np.array(Z, dtype=np.float64, order='F', copy=True)
    tolerance = EPS * max(A.shape) * amax(A)
    LU, _, _ = dgetrf(A, overwrite_a=True)
    rank = int(np.count_nonzero(np.abs(LU.diagonal()) > tolerance))
    if rank == min(A.shape):
        return rank
    np.copyto(A, Z)
    return elimination_rank(A, tolerance)

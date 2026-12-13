"""Norm-ordered LU. DGETRF for real double-precision matrices."""

import numpy as np
from rank_kernels import EPS, amax
from scipy.linalg.lapack import dgetrf


def fast_lu_factor(Z):
    """Factor a private Fortran copy for standalone use."""
    Z1 = np.array(Z, dtype=np.float64, order="F", copy=True)
    LU, _, _ = dgetrf(Z1, overwrite_a=True)
    return LU


def ranklu_preordered(Z):
    """M4. Sort columns by decreasing squared norm and save the input scale before overwriting the matrix."""
    Z = np.asarray(Z, dtype=np.float64)

    if Z.shape[0] > Z.shape[1]:
        Z = Z.T

    order = np.argsort(np.einsum('ij,ij->j', Z, Z))[::-1]
    A = np.asfortranarray(Z[:, order], dtype=np.float64)
    scale = amax(A)
    LU, _, _ = dgetrf(A, overwrite_a=True)
    tolerance = (
        EPS
        * max(Z.shape)
        * scale
    )
    return int(np.count_nonzero(np.abs(LU.diagonal()) > tolerance))

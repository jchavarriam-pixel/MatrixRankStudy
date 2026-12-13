"""RankLU accelerated. GETRF for real double-precision matrices."""

import numpy as np
from scipy.linalg.lapack import get_lapack_funcs


def ranklu_accelerated(Z):
    """M3. Count compact LU diagonal entries above the fixed absolute threshold 1e-7. This timing control can miss off-diagonal pivots."""
    Z = np.asarray(Z)
    if Z.shape[0] > Z.shape[1]:
        Z = Z.T

    Z = np.array(Z, dtype=np.result_type(Z, np.float64), order="F", copy=True)
    getrf, = get_lapack_funcs(("getrf",), (Z,))
    LU, _, _ = getrf(Z, overwrite_a=True)
    return int(np.count_nonzero(np.abs(np.diag(LU)) > 1e-7))

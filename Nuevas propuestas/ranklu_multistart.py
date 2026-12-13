"""Multistart LU. DGETRF for real double-precision matrices."""

import numpy as np
from rank_kernels import EPS, amax
from functools import lru_cache
from scipy.linalg.lapack import dgetrf


def _getrf_rank(A, tolerance):
    """Overwrite a private copy and count diagonal magnitudes strictly above the threshold."""
    LU, _, _ = dgetrf(A, overwrite_a=True)
    return int(np.count_nonzero(np.abs(LU.diagonal()) > tolerance))


@lru_cache(maxsize=128)
def _random_order(columns):
    """Cache a deterministic permutation by oriented column count."""
    return np.random.default_rng(0).permutation(columns)


def ranklu_multistart(Z):
    """M6. Retain the largest count over original, norm-sorted and seeded column orders. Stop at full rank."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] > Z.shape[1]:
        Z = Z.T

    tolerance = (
        EPS
        * max(Z.shape)
        * amax(Z)
    )
    rank = _getrf_rank(np.array(Z, dtype=np.float64, order="F", copy=True), tolerance)
    limit = min(Z.shape)
    if rank == limit:
        return rank
    order = np.argsort(np.einsum('ij,ij->j', Z, Z))[::-1]
    rank = max(rank, _getrf_rank(
        np.asfortranarray(Z[:, order], dtype=np.float64), tolerance
    ))
    if rank == limit:
        return rank
    order = _random_order(Z.shape[1])
    return max(rank, _getrf_rank(
        np.asfortranarray(Z[:, order], dtype=np.float64), tolerance
    ))


def ranklu_multistart_qr(Z):
    """M17. Use M6 as a full-rank screen and replace deficient counts with M10 on the original matrix."""
    from rankqr_lapack import rankqr_lapack
    r = ranklu_multistart(Z)
    return r if r == min(Z.shape) else rankqr_lapack(Z)

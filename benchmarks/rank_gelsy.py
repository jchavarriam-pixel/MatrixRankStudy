"""Effective rank. DGELSY for real double-precision matrices."""

import numpy as np
from functools import lru_cache
from scipy.linalg.lapack import dgelsy, dgelsy_lwork
from rank_kernels import EPS, buffer


@lru_cache(maxsize=128)
def _workspace(m, n):
    """Cache the workspace requested by LAPACK for this tall shape."""
    return int(dgelsy_lwork(m, n, 1,
                            np.finfo(np.float64).eps * max(m, n))[0])


def rank_gelsy(Z):
    """M12. Obtain the effective rank from the least-squares driver using one zero right-hand side."""
    Z = np.asarray(Z)
    A = np.array(Z.T if Z.shape[0] < Z.shape[1] else Z,
                 dtype=np.float64, order="F", copy=True)
    m, n = A.shape
    cond = EPS * max(m, n)
    b = buffer('gelsy_b', (m, 1))
    jpvt = buffer('gelsy_piv', (n,), np.int32)
    b.fill(0)
    jpvt.fill(0)
    _, _, _, rank, _ = dgelsy(
        A, b, jpvt, cond, _workspace(m, n),
        overwrite_a=True, overwrite_b=True
    )
    return int(rank)

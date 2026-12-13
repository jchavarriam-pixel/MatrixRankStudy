"""Pivoted Gram factorization. DSYRK, DPSTRF for real double-precision matrices."""

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpstrf
from rank_kernels import EPS, buffer


def rank_gram_pstrf(Z):
    """M14. Form the upper triangle of the smaller Gram matrix and read the rank returned by pivoted Cholesky."""
    A = np.asfortranarray(Z, dtype=np.float64)
    p = min(A.shape)
    gram = dsyrk(1.0, A, trans=int(A.shape[0] > A.shape[1]),
                 c=buffer('gram', (p, p)), beta=0.0, overwrite_c=True)
    scale = float(np.max(np.diag(gram)))
    if scale <= 0.0:
        return 0
    tolerance = EPS * p * scale
    _, _, rank, _ = dpstrf(gram, tol=tolerance, overwrite_a=True)
    return int(rank)


def rank_gram_qr(Z):
    """M21. Accept M14 at full rank only. Recompute on the original matrix with M10 otherwise."""
    from rankqr_lapack import rankqr_lapack
    r = rank_gram_pstrf(Z)
    return r if r == min(Z.shape) else rankqr_lapack(Z)

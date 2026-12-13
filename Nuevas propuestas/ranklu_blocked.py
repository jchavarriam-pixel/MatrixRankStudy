"""Norm-selected panels. DGETRF, DSWAP, DTRSM, DGEMM for real double-precision matrices."""
import numpy as np
from scipy.linalg.blas import dgemm, dtrsm, dswap
from scipy.linalg.lapack import dgetrf, dgeqp3
from rank_kernels import EPS, amax, pivoted_qr_work
from rank_elimination import elimination_rank


def ranklu_blocked(Z, block_size=32):
    """M18. Partition the strongest columns into a panel. Use complete elimination on the unfactored residual if the panel is deficient."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    tol = EPS * max(R.shape) * amax(R)
    rank = 0
    while min(R.shape):
        m, n = R.shape
        b = min(block_size, m)
        norms = np.einsum('ij,ij->j', R, R)
        order = np.argpartition(-norms, b - 1)
        R = np.asfortranarray(R[:, order])
        panel, piv, _ = dgetrf(R[:, :b].copy(order='F'), overwrite_a=True)
        # Restart on R, whose values were preserved by factoring a panel copy.
        if np.any(np.abs(panel.diagonal()) <= tol):
            return rank + elimination_rank(R, tol)
        rank += b
        if b == m:
            break
        T = R[:, b:].copy(order='F')
        data = T.ravel(order='F')
        for k, i in enumerate(piv):
            # Replay zero-based GETRF row interchanges on the trailing columns.
            if i != k:
                dswap(data, data, n=n - b, offx=k, incx=m, offy=int(i), incy=m)
        U12 = dtrsm(1.0, np.asfortranarray(panel[:b, :]), T[:b, :].copy(order='F'), lower=1, diag=1, overwrite_b=True)
        R = dgemm(-1.0, np.asfortranarray(panel[b:, :]), U12, beta=1.0, c=T[b:, :].copy(order='F'), overwrite_c=True)
    return int(rank)


def ranklu_blocked_qr(Z, block_size=32):
    """M19. Use a pivoted QR permutation for panel selection, then apply the same LU panel update as M18."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    tol = EPS * max(R.shape) * amax(R)
    rank = 0
    while min(R.shape):
        m, n = R.shape
        b = min(block_size, m)
        _, piv, _, _, _ = dgeqp3(R.copy(order='F'), lwork=pivoted_qr_work(m, n), overwrite_a=True)
        order = piv - 1
        R = np.asfortranarray(R[:, order])
        panel, piv, _ = dgetrf(R[:, :b].copy(order='F'), overwrite_a=True)
        # Restart on R, whose values were preserved by factoring a panel copy.
        if np.any(np.abs(panel.diagonal()) <= tol):
            return rank + elimination_rank(R, tol)
        rank += b
        if b == m:
            break
        T = R[:, b:].copy(order='F')
        data = T.ravel(order='F')
        for k, i in enumerate(piv):
            # Replay zero-based GETRF row interchanges on the trailing columns.
            if i != k:
                dswap(data, data, n=n - b, offx=k, incx=m, offy=int(i), incy=m)
        U12 = dtrsm(1.0, np.asfortranarray(panel[:b, :]), T[:b, :].copy(order='F'), lower=1, diag=1, overwrite_b=True)
        R = dgemm(-1.0, np.asfortranarray(panel[b:, :]), U12, beta=1.0, c=T[b:, :].copy(order='F'), overwrite_c=True)
    return int(rank)

"""Bilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices."""
import numpy as np
from scipy.linalg.blas import dgemm, dnrm2
from rank_kernels import EPS, thin_q, thin_q_pivoted


def rankutv_blocked(Z, block_size=32):
    """M15. Build a right basis from a transposed product with seed 1 before sampling the left range."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(1)
    rank = 0
    while rank < m:
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((m, width)))
        V, right_rank = thin_q(dgemm(1.0, R, omega, trans_a=True))
        if not right_rank:
            break
        Y = dgemm(1.0, R, V)
        Q, detected = thin_q(Y)
        if not detected:
            break
        C = dgemm(1.0, Q, R, trans_a=True)
        R = dgemm(-1.0, Q, C, beta=1.0, c=R, overwrite_c=True)
        rank += detected
        if detected < width:
            break
    return int(rank)


def rankutv_blocked_balanced(Z, block_size=32):
    """M24. Use pivoted QR for both bases and project the left sample once against the accumulated basis."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(1)
    rank = 0
    tolerance = EPS * max(m, n) * dnrm2(R.ravel(order='F'))
    basis = np.empty((m, m), order='F')
    while rank < m:
        if dnrm2(R.ravel(order='F')) <= tolerance:
            break
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((m, width)))
        V, right_rank = thin_q_pivoted(dgemm(1.0, R, omega, trans_a=True))
        if not right_rank:
            break
        Y = dgemm(1.0, R, V)
        if rank:
            B = basis[:, :rank]
            C = dgemm(1.0, B, Y, trans_a=True)
            Y = dgemm(-1.0, B, C, beta=1.0, c=Y, overwrite_c=True)
        Q, detected = thin_q_pivoted(Y)
        if not detected:
            break
        C = dgemm(1.0, Q, R, trans_a=True)
        R = dgemm(-1.0, Q, C, beta=1.0, c=R, overwrite_c=True)
        basis[:, rank:rank + detected] = Q
        rank += detected
    return int(rank)


def rankutv_blocked_reorthogonalized(Z, block_size=32):
    """M25. Repeat the left-sample projection on the old basis and correct the residual using the expanded basis."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(1)
    rank = 0
    tolerance = EPS * max(m, n) * dnrm2(R.ravel(order='F'))
    basis = np.empty((m, m), order='F')
    while rank < m:
        if dnrm2(R.ravel(order='F')) <= tolerance:
            break
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((m, width)))
        V, right_rank = thin_q_pivoted(dgemm(1.0, R, omega, trans_a=True))
        if not right_rank:
            break
        Y = dgemm(1.0, R, V)
        if rank:
            B = basis[:, :rank]
            C = dgemm(1.0, B, Y, trans_a=True)
            Y = dgemm(-1.0, B, C, beta=1.0, c=Y, overwrite_c=True)
            C = dgemm(1.0, B, Y, trans_a=True)
            Y = dgemm(-1.0, B, C, beta=1.0, c=Y, overwrite_c=True)
        Q, detected = thin_q_pivoted(Y)
        if not detected:
            break
        C = dgemm(1.0, Q, R, trans_a=True)
        R = dgemm(-1.0, Q, C, beta=1.0, c=R, overwrite_c=True)
        basis[:, rank:rank + detected] = Q
        # Only the extra residual correction includes the new block.
        B = basis[:, :rank + detected]
        C = dgemm(1.0, B, R, trans_a=True)
        R = dgemm(-1.0, B, C, beta=1.0, c=R, overwrite_c=True)
        rank += detected
    return int(rank)

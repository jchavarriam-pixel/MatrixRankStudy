"""Unilateral sampling. DGEMM, DGEQRF, DORGQR for real double-precision matrices."""
import numpy as np
from scipy.linalg.blas import dgemm, dnrm2
from rank_kernels import EPS, thin_q, thin_q_pivoted


def rank_sketch_adaptive(Z, block_size=32):
    """M13. Project a Gaussian sample with seed 0, retain a QR prefix and stop on a short block."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(0)
    rank = 0
    while rank < m:
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((n, width)))
        Y = dgemm(1.0, R, omega)
        Q, detected = thin_q(Y)
        if not detected:
            break
        C = dgemm(1.0, Q, R, trans_a=True)
        R = dgemm(-1.0, Q, C, beta=1.0, c=R, overwrite_c=True)
        rank += detected
        if detected < width:
            break
    return int(rank)


def rank_sketch_adaptive_balanced(Z, block_size=32):
    """M22. Use pivoted QR and remove the existing basis once from the sample. Check the residual norm at each step."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(0)
    rank = 0
    tolerance = EPS * max(m, n) * dnrm2(R.ravel(order='F'))
    basis = np.empty((m, m), order='F')
    while rank < m:
        if dnrm2(R.ravel(order='F')) <= tolerance:
            break
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((n, width)))
        Y = dgemm(1.0, R, omega)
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


def rank_sketch_adaptive_reorthogonalized(Z, block_size=32):
    """M23. Project the sample twice against the previous basis and the residual once more against the expanded basis."""
    R = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z, dtype=np.float64, order='F', copy=True)
    m, n = R.shape
    rng = np.random.default_rng(0)
    rank = 0
    tolerance = EPS * max(m, n) * dnrm2(R.ravel(order='F'))
    basis = np.empty((m, m), order='F')
    while rank < m:
        if dnrm2(R.ravel(order='F')) <= tolerance:
            break
        width = min(block_size, m - rank)
        omega = np.asfortranarray(rng.standard_normal((n, width)))
        Y = dgemm(1.0, R, omega)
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

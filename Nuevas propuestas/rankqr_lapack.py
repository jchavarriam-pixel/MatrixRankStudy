"""Pivoted QR. DGEQP3 for real double-precision matrices."""

import numpy as np
from scipy.linalg.lapack import dgeqp3
from rank_kernels import EPS, amax, pivoted_qr_work


def rankqr_lapack(Z):
    """M10. Count significant diagonal entries of the compact R factor without forming Q."""
    Z = np.asarray(Z)
    if Z.shape[0] < Z.shape[1]:
        Z = Z.T

    A = np.array(Z, dtype=np.float64, order="F", copy=True)
    tolerance = EPS * max(A.shape) * amax(A)
    QR, _, _, _, _ = dgeqp3(A, lwork=pivoted_qr_work(*A.shape), overwrite_a=True)
    return int(np.count_nonzero(np.abs(QR.diagonal()) > tolerance))

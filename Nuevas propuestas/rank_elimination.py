"""Eliminate one pivot at a time in a private wide residual. The caller supplies a tolerance fixed from the initial matrix."""
import numpy as np
from scipy.linalg.blas import dger, dswap


def elimination_rank(A, tolerance):
    """Consume the residual with global maximum pivoting and a fixed absolute tolerance."""
    rank = 0
    while min(A.shape):
        m, n = A.shape
        i, j = np.unravel_index(np.argmax(np.abs(A)), A.shape)
        if abs(A[i, j]) <= tolerance:
            break
        data = A.ravel(order='F')
        if i:
            dswap(data, data, n=n, offx=0, incx=m, offy=int(i), incy=m)
        if j:
            dswap(data, data, n=m, offx=0, offy=int(j) * m)
        rank += 1
        if min(m, n) == 1:
            break
        x = A[1:, 0] / A[0, 0]
        y = A[0, 1:]
        trailing = np.array(A[1:, 1:], order='F', copy=True)
        A = dger(-1.0, x, y, a=trailing, overwrite_a=True)
    return rank


def elimination_rank_rook(A, tolerance):
    """Search locally, falling back to a global search on stagnation or a small pivot."""
    rank = 0
    while min(A.shape):
        m, n = A.shape
        j = 0
        for _ in range(m + n):
            i = int(np.argmax(np.abs(A[:, j])))
            next_j = int(np.argmax(np.abs(A[i, :])))
            if next_j == j:
                break
            j = next_j
        else:
            i, j = np.unravel_index(np.argmax(np.abs(A)), A.shape)
        if abs(A[i, j]) <= tolerance:
            i, j = np.unravel_index(np.argmax(np.abs(A)), A.shape)
        if abs(A[i, j]) <= tolerance:
            break
        data = A.ravel(order='F')
        if i:
            dswap(data, data, n=n, offx=0, incx=m, offy=int(i), incy=m)
        if j:
            dswap(data, data, n=m, offx=0, offy=int(j) * m)
        rank += 1
        if min(m, n) == 1:
            break
        x = A[1:, 0] / A[0, 0]
        y = A[0, 1:]
        trailing = np.array(A[1:, 1:], order='F', copy=True)
        A = dger(-1.0, x, y, a=trailing, overwrite_a=True)
    return rank

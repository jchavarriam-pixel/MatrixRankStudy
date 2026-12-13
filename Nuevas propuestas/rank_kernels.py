"""Provide shared double-precision QR kernels, cached workspace sizes and thread-local scratch storage."""
from functools import lru_cache
from threading import local
import numpy as np
from scipy.linalg.lapack import dgeqp3, dgeqrf, dgeqrf_lwork, dorgqr

EPS = np.finfo(np.float64).eps
_state = local()


def buffer(key, shape, dtype=np.float64):
    """Reuse Fortran storage within a thread. Callers must overwrite stale entries before reading them."""
    cache = getattr(_state, 'buffers', None)
    if cache is None:
        cache = _state.buffers = {}
    tag = (key, shape, np.dtype(dtype).str)
    if tag not in cache:
        if len(cache) >= 12:
            cache.clear()
        cache[tag] = np.empty(shape, dtype=dtype, order='F')
    return cache[tag]


def amax(A):

    """Combine the two signed extrema without allocating abs(A)."""
    return max(abs(A.max()), abs(A.min()))


@lru_cache(maxsize=128)
def qr_work(m, n):
    """Query the optimal DGEQRF workspace once per matrix shape."""
    return int(dgeqrf_lwork(m, n)[0])


@lru_cache(maxsize=128)
def pivoted_qr_work(m, n):
    """Use the LAPACK query convention lwork=-1 and cache the DGEQP3 size."""
    A = np.empty((m, n), order='F')
    return int(dgeqp3(A, lwork=-1, overwrite_a=True)[3][0])


@lru_cache(maxsize=128)
def q_work(m, n):
    """Query DORGQR for the exact number of retained reflectors."""
    A = np.empty((m, n), order='F')
    tau = np.empty(n)
    return int(dorgqr(A, tau, lwork=-1, overwrite_a=True)[1][0])


def thin_q(Y):
    """Stop at the first small pivot and form Q from the contiguous reflector prefix."""
    m, n = Y.shape
    qr, tau, _, _ = dgeqrf(Y, lwork=qr_work(m, n), overwrite_a=True)
    d = np.abs(qr.diagonal())
    threshold = EPS * max(m, n) * d.max()

    # Keep a prefix of reflectors, even if later diagonal entries are large.
    small = np.flatnonzero(d <= threshold)
    r = int(small[0]) if small.size else len(d)
    if not r:
        return (None, 0)
    Q, _, _ = dorgqr(qr[:, :r], tau[:r], lwork=q_work(m, r), overwrite_a=True)
    return (Q, r)


def thin_q_pivoted(Y):
    """Pivot the sample before testing the consecutive diagonal prefix."""
    m, n = Y.shape
    qr, _, tau, _, _ = dgeqp3(Y, lwork=pivoted_qr_work(m, n), overwrite_a=True)
    d = np.abs(qr.diagonal())
    threshold = EPS * max(m, n) * d.max()

    # Keep a prefix of reflectors, even if later diagonal entries are large.
    small = np.flatnonzero(d <= threshold)
    r = int(small[0]) if small.size else len(d)
    if not r:
        return (None, 0)
    Q, _, _ = dorgqr(qr[:, :r], tau[:r], lwork=q_work(m, r), overwrite_a=True)
    return (Q, r)

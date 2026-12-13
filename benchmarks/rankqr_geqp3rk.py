"""Bind the LP64 DGEQP3RK entry point from the SciPy wheel. Do not use this ABI with ILP64 integer arguments."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from rank_kernels import buffer


_DLL_HANDLES = []


@lru_cache(maxsize=1)
def _dgeqp3rk():
    """Resolve the symbol once and keep its DLL directory handle alive on Windows."""
    libdir = Path(scipy.__file__).resolve().parent.parent / "scipy.libs"
    if os.name == "nt":
        _DLL_HANDLES.append(os.add_dll_directory(str(libdir)))
        loader = ctypes.WinDLL
        patterns = ("*openblas*.dll", "*lapack*.dll")
    else:
        loader = ctypes.CDLL
        patterns = ("*openblas*.so*", "*lapack*.so*", "*openblas*.dylib")

    libraries = [path for pattern in patterns for path in libdir.glob(pattern)]
    for path in libraries:
        library = loader(str(path))
        for name in ("scipy_dgeqp3rk_", "scipy_dgeqp3rk", "dgeqp3rk_"):
            try:
                function = getattr(library, name)
            except AttributeError:
                continue
            ip = ctypes.POINTER(ctypes.c_int)
            dp = ctypes.POINTER(ctypes.c_double)
            function.argtypes = [
                ip, ip, ip, ip, dp, dp, dp, ip, ip, dp, dp,
                ip, dp, dp, ip, ip, ip,
            ]
            function.restype = None
            return function
    raise RuntimeError("La biblioteca LAPACK de SciPy no expone DGEQP3RK")


def _call(A, relative_tolerance, work, lwork):
    """Pass LP64 integers and doubles by reference. Reset pivots before each query or factorization."""
    function = _dgeqp3rk()
    m, n = A.shape
    integer = ctypes.c_int
    real = ctypes.c_double
    m_c, n_c, nrhs, kmax = integer(m), integer(n), integer(0), integer(min(m, n))
    lda, k, lwork_c, info = integer(max(1, m)), integer(), integer(lwork), integer()
    abstol, reltol = real(-1.0), real(relative_tolerance)
    maxnorm, relmaxnorm = real(), real()
    jpiv = buffer('geqp3rk_piv', (max(1, n),), np.int32)
    jpiv.fill(0)
    tau = buffer('geqp3rk_tau', (max(1, min(m, n)),))
    iwork = buffer('geqp3rk_iwork', (max(1, n - 1),), np.int32)
    ip = ctypes.POINTER(ctypes.c_int)
    dp = ctypes.POINTER(ctypes.c_double)
    function(
        ctypes.byref(m_c), ctypes.byref(n_c), ctypes.byref(nrhs),
        ctypes.byref(kmax), ctypes.byref(abstol), ctypes.byref(reltol),
        A.ctypes.data_as(dp), ctypes.byref(lda), ctypes.byref(k),
        ctypes.byref(maxnorm), ctypes.byref(relmaxnorm),
        jpiv.ctypes.data_as(ip), tau.ctypes.data_as(dp),
        work.ctypes.data_as(dp), ctypes.byref(lwork_c),
        iwork.ctypes.data_as(ip), ctypes.byref(info),
    )
    return k.value


@lru_cache(maxsize=128)
def _workspace(m, n):
    """Cache the workspace requested by LAPACK for this tall shape."""
    A = np.empty((m, n), dtype=np.float64, order="F")
    query = np.empty(1, dtype=np.float64)
    _call(A, np.finfo(np.float64).eps * max(m, n), query, -1)
    return max(1, 3 * n - 1, int(query[0]))


def rankqr_geqp3rk(Z):
    """M11. Read the stopping rank K from the LP64 LAPACK routine with relative tolerance q times machine epsilon."""
    Z = np.asarray(Z)
    A = np.array(Z.T if Z.shape[0] < Z.shape[1] else Z,
                 dtype=np.float64, order="F", copy=True)
    relative_tolerance = np.finfo(np.float64).eps * max(A.shape)
    lwork = _workspace(*A.shape)
    return int(_call(A, relative_tolerance, buffer('geqp3rk_work', (lwork,)), lwork))

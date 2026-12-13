"""Construct real dense test matrices from a family name, dimensions, prescribed rank and caller-supplied random generator.

The classical examples follow Higham, Algorithm 694 (doi:10.1145/114697.116805).
The prescribed spectra follow the xLATMS construction idea using NumPy QR.
See https://www.netlib.org/lapack/explore-html/da/d00/dlatms_8f.html
"""

from __future__ import annotations

import numpy as np


FAMILIES = (
    "gaussian",
    "random_gaussian_full",
    "random_uniform_full",
    "random_rademacher_full",
    "random_sparse_full",
    "latms_geometric",
    "latms_rank_deficient",
    "column_permuted",
    "hilbert",
    "lotkin",
    "kahan",
    "grcar",
    "pascal",
    "vandermonde",
)

RANK_PARAMETER_FAMILIES = {
    "gaussian", "latms_rank_deficient", "column_permuted"
}

SOURCES = {
    "gaussian": "control aleatorio",
    "random_gaussian_full": "aleatoria normal N(0,1), rango completo",
    "random_uniform_full": "aleatoria uniforme U(-1,1), rango completo",
    "random_rademacher_full": "Rademacher {-1,+1} con bloque triangular no singular",
    "random_sparse_full": "aleatoria dispersa con bloque dominante, rango completo",
    "latms_geometric": "LAPACK xLATMS, MODE=3",
    "latms_rank_deficient": "LAPACK xLATMS, espectro prescrito",
    "column_permuted": "xLATMS con columnas permutadas",
    "hilbert": "Higham, Algorithm 694",
    "lotkin": "Higham, Algorithm 694",
    "kahan": "Higham, Algorithm 694",
    "grcar": "Higham, Algorithm 694",
    "pascal": "Higham, Algorithm 694",
    "vandermonde": "Higham, Algorithm 694",
}


def _orthogonal(rows: int, columns: int, rng: np.random.Generator):
    """Return an orthonormal frame sampled using a Gaussian QR factorization."""
    Q, _ = np.linalg.qr(rng.standard_normal((rows, columns)), mode="reduced")
    return Q


def _from_singular_values(rows, columns, singular_values, rng):
    """Apply the prescribed spectrum between two random orthonormal frames."""
    p = min(rows, columns)
    U = _orthogonal(rows, p, rng)
    V = _orthogonal(columns, p, rng)
    return (U * np.asarray(singular_values)) @ V.T


def _pascal(rows, columns):
    """Build a rectangular Pascal array and rescale when the entries remain finite."""
    A = np.ones((rows, columns), dtype=float)
    for i in range(1, rows):
        for j in range(1, columns):
            A[i, j] = A[i - 1, j] + A[i, j - 1]
    maximum = np.max(A)
    return A / maximum if np.isfinite(maximum) and maximum else A


def build_literature_matrix(family, rows, columns, rank, rng):
    """Generate the chosen family using the supplied random stream and shape."""
    p = min(rows, columns)
    rank = max(1, min(int(rank), p))

    if family == "gaussian":
        if rank == p:
            return rng.standard_normal((rows, columns))
        return (rng.standard_normal((rows, rank))
                @ rng.standard_normal((rank, columns)))

    if family == "random_gaussian_full":
        return rng.standard_normal((rows, columns))

    if family == "random_uniform_full":
        return rng.uniform(-1.0, 1.0, (rows, columns))

    if family == "random_rademacher_full":
        A = rng.choice((-1.0, 1.0), size=(rows, columns))
        A[:p, :p] = np.triu(A[:p, :p])
        return A

    if family == "random_sparse_full":
        A = rng.uniform(-1.0, 1.0, (rows, columns))
        A *= rng.random((rows, columns)) < 0.1
        block = A[:p, :p]
        diagonal = np.arange(p)
        # The row sum includes the original diagonal inside the leading square block.
        block[diagonal, diagonal] = np.sum(np.abs(block), axis=1) + 1.0
        return A

    if family == "latms_geometric":

        singular_values = np.geomspace(1.0, 1e-14, p) if p > 1 else [1.0]
        return _from_singular_values(rows, columns, singular_values, rng)

    if family in {"latms_rank_deficient", "column_permuted"}:
        singular_values = np.zeros(p)
        singular_values[:rank] = np.geomspace(1.0, 1e-6, rank)
        A = _from_singular_values(rows, columns, singular_values, rng)
        if family == "column_permuted":

            # Apply a cyclic shift without changing the prescribed spectrum.
            A = A[:, np.roll(np.arange(columns), max(1, columns // 3))]
        return A

    i = np.arange(rows)[:, None]
    j = np.arange(columns)[None, :]

    if family == "hilbert":
        return 1.0 / (i + j + 1.0)

    if family == "lotkin":
        A = 1.0 / (i + j + 1.0)
        A[0, :] = 1.0
        return A

    if family == "kahan":
        theta = 1.2
        sine, cosine = np.sin(theta), np.cos(theta)
        C = np.where(j < i, 0.0, np.where(j == i, 1.0, -cosine))
        return (sine ** np.arange(rows))[:, None] * C

    if family == "grcar":
        difference = j - i
        return np.where(difference == -1, -1.0,
                        np.where((0 <= difference) & (difference <= 3), 1.0, 0.0))

    if family == "pascal":
        return _pascal(rows, columns)

    if family == "vandermonde":
        nodes = np.linspace(0.0, 1.0, rows)
        return np.vander(nodes, N=columns, increasing=True)

    raise ValueError(f"Familia desconocida: {family}")

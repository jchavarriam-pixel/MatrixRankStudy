"""Complete elimination. DSWAP, DGER for real double-precision matrices."""
import numpy as np
from rank_kernels import EPS, amax
from rank_elimination import elimination_rank


def ranklu_complete(Z):
    """M9. Find the global absolute maximum at every step and update the shrinking residual."""
    A = np.array(Z.T if Z.shape[0] > Z.shape[1] else Z,
                 dtype=np.float64, order="F", copy=True)
    return elimination_rank(A, EPS * max(A.shape) * amax(A))

"""Check rank recovery, input preservation and reuse of work arrays on small matrices."""
import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rank_variants import extra_methods
from rankqr_lapack import rankqr_lapack
from rankqr_geqp3rk import rankqr_geqp3rk
from rank_gelsy import rank_gelsy
from rank_gram_pstrf import rank_gram_pstrf
from ranklu_rook import ranklu_rook
from ranklu_complete import ranklu_complete
from rank_kernels import pivoted_qr_work


class Optimizations(unittest.TestCase):
    def test_known_rank_and_input_preservation(self):
        """Verify known rank and input preservation."""
        rng = np.random.default_rng(70)
        methods = [(name, f) for name, _, f in extra_methods()]
        methods += [(f.__name__, f) for f in
                    (rankqr_lapack, rankqr_geqp3rk, rank_gelsy,
                     rank_gram_pstrf, ranklu_rook, ranklu_complete)]
        for m, n in [(7, 11), (11, 7), (70, 90), (90, 70), (70, 70)]:
            for r in sorted({0, 3, min(m, n) // 2, min(m, n)}):
                U = np.linalg.qr(rng.normal(size=(m, min(m, n))))[0]
                V = np.linalg.qr(rng.normal(size=(n, min(m, n))))[0]
                A = np.asfortranarray(U[:, :r] @ V[:, :r].T)
                saved = A.copy()
                for name, f in methods:
                    with self.subTest(method=name, shape=(m, n), rank=r):
                        self.assertEqual(f(A), r)
                        np.testing.assert_array_equal(A, saved)

    def test_off_diagonal_and_zero_leading_block(self):
        """Verify off diagonal and zero leading block."""
        A = np.zeros((70, 90), order='F')
        A[35:, 50:85] = np.eye(35)
        for _, _, f in extra_methods():
            self.assertEqual(f(A), 35)
        self.assertEqual(ranklu_rook(A), 35)
        self.assertEqual(ranklu_complete(A), 35)

    def test_mutable_buffers_repeated_and_parallel(self):

        """Verify mutable buffers repeated and parallel."""
        matrices = [np.eye(40), np.zeros((40, 40)), np.diag([1.] * 13 + [0.] * 27)]
        expected = [40, 0, 13] * 4
        for f in (rankqr_geqp3rk, rank_gelsy, rank_gram_pstrf):
            self.assertEqual([f(A) for A in matrices * 4], expected)
            with ThreadPoolExecutor(max_workers=3) as pool:
                self.assertEqual(list(pool.map(f, matrices * 4)), expected)

    def test_workspace_query_is_cached(self):
        """Verify workspace query is cached."""
        pivoted_qr_work.cache_clear()
        first = pivoted_qr_work(90, 70)
        self.assertGreaterEqual(first, 3 * 70 + 1)
        self.assertEqual(first, pivoted_qr_work(90, 70))
        self.assertEqual(pivoted_qr_work.cache_info().hits, 1)


if __name__ == '__main__':
    unittest.main()

import unittest

import numpy as np

from run import R, step


class RetryTest(unittest.TestCase):
    def trial(self, eta, f, y, h, check=None):
        s = R._stats(None)
        fy, d = R._eval(f, y, s, check)
        out = step(f, y, fy, d, h, 1.0, s, admissible=check, eta=eta)
        return out, s

    def test_margin_and_guard(self):
        for eta in (1.0, 0.99, 0.95, 0.9):
            f = lambda y: (np.ones_like(y), 0.1 if y[0] < 0.05 else 0.02)
            (y, h, _, _), s = self.trial(eta, f, np.array([0.0]), 0.31)
            self.assertGreater(s["bound_rejects"], 0)
            self.assertEqual(s["violations"], 0)
            self.assertLessEqual(h, 0.12 * eta + 1e-15)
            np.testing.assert_allclose(y, [h], atol=1e-15)

    def test_no_reject_identical(self):
        f = lambda y: (-y, 1.0)
        for eta in (0.99, 0.95, 0.9):
            a, s = self.trial(1.0, f, np.array([1.0]), 0.1)
            b, t = self.trial(eta, f, np.array([1.0]), 0.1)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(s["nf"], t["nf"])
            self.assertEqual(t["rejected"], 0)

    def test_invalid_guard(self):
        def f(y):
            assert y[0] > 0
            return -10 * y, 1.0

        (y, h, _, _), s = self.trial(
            0.95, f, np.array([1.0]), 1.0, lambda y: bool(y[0] > 0)
        )
        self.assertGreater(s["invalid_rejects"], 0)
        self.assertGreater(y[0], 0)

    def test_original_retry_equivalence(self):
        f = lambda y: (np.ones_like(y), 0.1 if y[0] < 0.05 else 0.02)
        a, s = self.trial(1.0, f, np.array([0.0]), 0.31)
        t = R._stats(None)
        u = np.array([0.0])
        fy, d = R._eval(f, u, t, None)
        b = R.rk_step_c(f, u, fy, d, 0.31, 1.0, t)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(s["nf"], t["nf"])
        self.assertEqual(s["rejected"], t["rejected"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

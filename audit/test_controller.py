import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import phase4 as P
import cert_runners as R


class TestController(unittest.TestCase):
    def setUp(self):
        self.tab = P.load_table(78, "_mix")

    def test_constant_and_endpoint(self):
        for T in (0.0, 1e-20, 0.013, 1.001):
            for m in ("hb", "rk", "lmm"):
                f = lambda y: (np.zeros_like(y), np.inf)
                if m == "hb":
                    y, s = R.run_hb_c(f, np.array([3.0]), T, 0.9, self.tab)
                elif m == "rk":
                    y, s = R.run_rk_c(f, np.array([3.0]), T, 0.9)
                else:
                    y, s = R.run_lmm_c(f, np.array([3.0]), T, 0.9, sorted(self.tab))
                self.assertEqual(s["t_end"], T)
                np.testing.assert_allclose(y, [3.0], atol=1e-13)

    def test_invalid_initial_data(self):
        for d in (np.nan, -np.inf, 0.0, -1.0):
            for run in (
                lambda f: R.run_hb_c(f, np.array([1.0]), 1.0, 0.9, self.tab),
                lambda f: R.run_rk_c(f, np.array([1.0]), 1.0, 0.9),
            ):
                with self.assertRaises(R.InvalidStage):
                    run(lambda y: (np.zeros_like(y), d))
        with self.assertRaises(R.InvalidStage):
            R.run_rk_c(lambda y: (np.array([np.nan]), 1.0), np.array([1.0]), 1.0, 0.9)

    def test_guard_before_rhs(self):
        calls = []

        def f(y):
            assert y[0] > 0
            calls.append(float(y[0]))
            return -10 * y, 1.0  # deliberately too generous bound

        y, s = R.run_rk_c(
            f, np.array([1.0]), 1.0, 1.0, admissible=lambda y: bool(y[0] > 0)
        )
        self.assertGreater(s["invalid_rejects"], 0)
        self.assertGreater(y[0], 0)
        self.assertEqual(s["nf"], len(calls))

    def test_hb_guard_before_rhs(self):
        calls = []

        def f(y):
            assert y[0] > 0
            calls.append(float(y[0]))
            return -10 * y, 1.0

        y, s = R.run_hb_c(
            f, np.array([1.0]), 1.0, 1.0, self.tab, admissible=lambda y: bool(y[0] > 0)
        )
        self.assertGreater(s["invalid_rejects"], 0)
        self.assertGreater(y[0], 0)
        self.assertEqual(s["nf"], len(calls))

    def test_rejection_and_retry(self):
        def f(y):
            return np.ones_like(y), 0.1 if y[0] < 0.05 else 0.02

        for run in (
            lambda: R.run_hb_c(f, np.array([0.0]), 0.31, 1.0, self.tab),
            lambda: R.run_rk_c(f, np.array([0.0]), 0.31, 1.0),
        ):
            y, s = run()
            self.assertGreater(s["bound_rejects"], 0)
            self.assertEqual(s["violations"], 0)
            self.assertEqual(s["t_end"], 0.31)
            np.testing.assert_allclose(y, [0.31], atol=1e-12)

    def test_fixed_h_not_exempt(self):
        f = lambda y: (np.ones_like(y), 0.1 if y[0] < 0.05 else 0.02)
        y, s = R.run_hb_c(f, np.array([0.0]), 0.31, 1.0, self.tab, fixed_h=0.2)
        self.assertEqual(s["violations"], 0)
        self.assertEqual(s["t_end"], 0.31)

    def test_noncanonical_table_rejected(self):
        with self.assertRaises(ValueError):
            R.run_hb_c(lambda y: (y, 1.0), np.array([1.0]), 1.0, 0.9, dict(self.tab))

    def test_retry_exhaustion(self):
        def f(y):
            return np.ones_like(y), 1.0 if y[0] == 0 else np.nan

        with self.assertRaisesRegex(RuntimeError, "retry limit"):
            R.run_rk_c(f, np.array([0.0]), 1.0, 0.9)

    def test_sigma(self):
        with self.assertRaises(ValueError):
            R.run_rk_c(lambda y: (y, 1.0), np.array([1.0]), 1.0, 1.1)

    def test_canonical_step_matches_glm(self):
        for q, (S, T, r) in self.tab.items():
            yp = np.array([0.8, 0.7])
            yc = np.array([0.9, 0.6])
            f = lambda y: -y * y
            Fa = lambda y: (f(y), 10.0)

            a, _, _ = R.hb_trial(
                Fa,
                yp,
                yc,
                f(yp),
                f(yc),
                10.0,
                10.0,
                0.05,
                self.tab.canonical[q],
                R._stats(None),
                True,
                None,
            )
            b, _ = P.hb_step(f, S, T, 0.05, yp, yc, f(yp), f(yc))
            np.testing.assert_allclose(a, b, rtol=0, atol=3e-15)

    def test_hb_early_bound_reject(self):
        # The initial past FE bound fails before any new RHS is called.
        y = np.array([1.0])
        st = R._stats(None)

        def forbidden(v):
            raise AssertionError("should reject before RHS")

        with self.assertRaises(R.StepBound):
            R.hb_trial(
                forbidden,
                y,
                y,
                -y,
                -y,
                0.0001,
                0.0001,
                1.0,
                self.tab.canonical[1.0],
                st,
                True,
                None,
            )

        self.assertEqual(st["nf"], 0)

    def test_exact_boundary(self):
        from fractions import Fraction

        for h in np.linspace(0.001, 10, 50):
            for r in (2.132596, 3.5794, 6.0):
                d = h / r
                self.assertEqual(
                    R._within(h, r, d),
                    Fraction(float(h)) <= Fraction(r) * Fraction(float(d)),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

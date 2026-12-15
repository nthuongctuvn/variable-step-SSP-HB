import os
import sys
import unittest
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
os.chdir(root / "code")
sys.path.insert(0, str(root / "code"))

import phase4 as P
import cert_runners as R


class B4Tests(unittest.TestCase):
    def test_cap(self):
        tab = P.load_table(78, "_mix")
        r = tab[1.0][2]
        cases = [
            float(d)
            for d in np.linspace(0.001, 0.1, 1000)
            if not R._within(r * d, r, d)
        ]
        self.assertTrue(cases)
        for d in cases:
            self.assertTrue(R._within(R._hb_cap(1.0, r, d, True), r, d))
        one = P.HBTable({1.0: tab[1.0]})
        one.canonical = {1.0: tab.canonical[1.0]}
        d = cases[0]
        h = R._hb_cap(1.0, r, d, True)
        y, s = R.run_hb_c(
            lambda y: (np.zeros_like(y), d), np.ones(1), 10.5 * h, 1.0, one
        )
        self.assertEqual(s["restarts"], 0)
        self.assertEqual(s["steps"], 9)
        self.assertEqual(s["terminal_steps"], 1)

    def test_growth(self):
        tab = P.load_table(78, "_mix")
        one = P.HBTable({1.0: tab[1.0]})
        one.canonical = {1.0: tab.canonical[1.0]}
        f = lambda y: (np.ones_like(y), 0.01 if y[0] < 0.2 else 0.08)
        traces = [[], []]

        for g, tr in zip((None, 1.0625), traces):
            y, s = R.run_hb_c(f, np.zeros(1), 1.0, 0.9, one, trace=tr, restart_growth=g)
            self.assertAlmostEqual(y[0], 1.0, places=12)
            self.assertEqual(s["violations"], 0)
            self.assertTrue(all(a["q"] in (1.0, None) for a in tr))

        self.assertGreater(
            max(a["h"] for a in traces[1]), max(a["h"] for a in traces[0])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

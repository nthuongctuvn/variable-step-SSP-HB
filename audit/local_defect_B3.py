"""Independent high-precision local defect diagnostic, exact-input quadratic decay.
The stored binary64 canonical coefficients are used without alteration. No claim
of exact order is made: coefficient residuals can dominate at very small h.
"""

import json
import math
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
mp.mp.dps = 60
hs = [mp.mpf(1) / 2**j for j in range(2, 8)]
rows = []
for s in (7, 8):
    data = json.loads(
        (ROOT / "configs" / f"table_k2_s{s}_p5_fine_pol.json").read_text()
    )
    for q, P, Q, r in zip(data["q"], data["P"], data["Q"], data["C"]):
        P = [[mp.mpf(x) for x in row] for row in P]
        Q = [[mp.mpf(x) for x in row] for row in Q]
        r = mp.mpf(r)
        ratio = mp.mpf(q)
        errors = []

        for h in hs:
            # y(t)=1/(1+t), t_n=1, exact historical values.
            u = 1 / (2 - h / ratio)
            v = mp.mpf(1) / 2
            w = [u, v]
            for i in range(2, len(P)):
                w.append(
                    Q[i][0] * u
                    + Q[i][1] * v
                    + sum(P[i][j] * (w[j] - h / r * w[j] ** 2) for j in range(i))
                )
            errors.append(abs(w[-1] - 1 / (2 + h)))

        rates = [float(mp.log(a / b, 2)) for a, b in zip(errors[:-1], errors[1:])]

        rows.append(
            dict(
                method=f"HB{s}",
                q=q,
                h=[float(h) for h in hs],
                defect=[float(e) for e in errors],
                rates=rates,
            )
        )
        print(s, q, "rates", *[f"{a:.3f}" for a in rates])

(ROOT / "audit" / "local_defect_B3.json").write_text(
    json.dumps(dict(dps=mp.mp.dps, rows=rows), indent=2) + "\n"
)

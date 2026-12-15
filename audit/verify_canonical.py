import sys
import json
import hashlib
from pathlib import Path
from fractions import Fraction as F

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code"))

from canonical_tables import exact_ST
from check_B1 import residual

out = {}

for p in sorted((root / "configs").glob("table_k2_*.json")):
    d = json.loads(p.read_text())
    rs = []

    for i, q in enumerate(d["q"]):
        P, Q = np.array(d["P"][i]), np.array(d["Q"][i])
        r = d["C"][i]
        S, T = exact_ST(P, Q, r)
        assert S[:2] == [[1, 0], [0, 1]]
        assert all(sum(row) == 1 for row in S)
        e, e0 = residual(S, T, F(q))
        assert e0 == 0 and e < F(1, 10**13)
        assert np.array_equal(np.array(S, float), d["S"][i]) and np.array_equal(
            np.array(T, float), d["T"][i]
        )

        rs.append(
            dict(
                q=q,
                r=r,
                order_residual=float(e),
                row_residual=float(e0),
                theta=float(S[-1][0]),
                beta=float(max(map(max, T))),
            )
        )

    out[p.name] = rs
    print(p.name, "max order", max(x["order_residual"] for x in rs))

(root / "audit" / "canonical_audit.json").write_text(json.dumps(out, indent=2) + "\n")

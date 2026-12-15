"""Exact rational rooted-tree order-condition checks."""

import json
import glob
import sys
import hashlib
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache

import numpy as np


@lru_cache(None)
def order(t):
    return 1 + sum(map(order, t))


@lru_cache(None)
def gamma(t):
    from math import prod

    return order(t) * prod(map(gamma, t))


trees = [()]

for n in range(2, 6):
    old = trees[:]

    def forests(left, i=0):
        if left == 0:
            yield ()
            return
        for j in range(i, len(old)):
            w = order(old[j])
            if w <= left:
                for f in forests(left - w, j):
                    yield (old[j],) + f

    trees += list(forests(n - 1))

assert [sum(order(t) == k for t in trees) for k in range(1, 6)] == [1, 1, 2, 4, 9]


def canon(S, T, r):
    m = len(S)
    P = []
    Q = []

    # (I+rT)Q=S; (I+rT)P=rT
    for i in range(m):
        P.append(
            [
                r * T[i][j] - r * sum(T[i][k] * P[k][j] for k in range(i))
                for j in range(m)
            ]
        )
        Q.append(
            [S[i][j] - r * sum(T[i][k] * Q[k][j] for k in range(i)) for j in range(2)]
        )

    return P, Q


def minmat(A):
    return min(map(min, A))


def residual(S, T, q):
    m = len(S)
    a = []
    c = -1 / q
    vals = {}

    for t in trees:
        v = []
        for i in range(m):
            from math import prod

            v.append(
                S[i][0] * c ** order(t) / gamma(t)
                + sum(T[i][j] * prod(vals[u][j] for u in t) for j in range(i))
            )
        vals[t] = v
        a.append(abs(gamma(t) * v[-1] - 1))

    return max(a), max(abs(sum(s) - 1) for s in S)

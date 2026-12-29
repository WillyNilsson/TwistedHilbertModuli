"""Finite checks for the normalized Kalton--Peck example.

Hadamard, sign-doubling and graph identities are exact. The strip
examples are floating-point diagnostics. No finite test proves a limit.
"""
from fractions import Fraction as F
from collections import Counter
import cmath
import math
from random import Random

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def product(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)]
            for row in a]


def kron(a, b):
    return [[x*y for x in ra for y in rb] for ra in a for rb in b]


def order_twelve():
    def entry(i, j):
        if i == j:
            return 0
        if 5 in (i, j):
            return 1
        return 1 if (i - j) % 5 in (1, 4) else -1
    c = [[entry(i, j) for j in range(6)] for i in range(6)]
    assert product(c, c) == [[5 * (i == j) for j in range(6)] for i in range(6)]
    plus = [[c[i][j] + (i == j) for j in range(6)] for i in range(6)]
    minus = [[c[i][j] - (i == j) for j in range(6)] for i in range(6)]
    return [p + m for p, m in zip(plus, minus)] + [
        m + [-a for a in p] for p, m in zip(plus, minus)]


def signed(h, a):
    n = len(h)
    assert 0 < a <= 1
    assert h == [list(row) for row in zip(*h)]
    assert all(v in (-1, 1) for row in h for v in row)
    assert product(h, h) == [[n*(i == j) for j in range(n)] for i in range(n)]
    labels = [(i, s) for i in range(n) for s in (-1, 1)]
    p = [[(1 + s*r*a*h[i][j]) / (2*n) for j, r in labels]
         for i, s in labels]
    assert all(min(row) >= 0 and sum(row) == 1 for row in p)
    # The unnormalized odd input is tau times row j of H.
    inputs = [[r*x for x in h[j]] for j, r in labels]
    assert all(sum(col) == 0 for col in zip(*inputs))
    assert product(p, inputs) == [
        [s*a*(i == k) for k in range(n)] for i, s in labels]
    even = [[int(j == k) for k in range(n)] for j, r in labels]
    assert all(value == F(1, n) for row in product(p, even) for value in row)
    return p


def check_graph(p, q):
    """Build the simple unweighted graph and check each frequency count."""
    r = len(p)
    assert p == [list(row) for row in zip(*p)]
    m = [[math.floor((q+1)*v) if i != j else 0 for j, v in enumerate(row)]
         for i, row in enumerate(p)]
    for i, row in enumerate(m):
        row[i] = q + 1 - sum(row)
        assert 0 <= min(row) and sum(row) == q+1
        assert sum(abs(F(v, q+1) - p[i][j])
                   for j, v in enumerate(row)) <= F(2*(r-1), q+1)
    plane = [(x, y) for x in range(q) for y in range(q)]
    basis = [(1, a) for a in range(q)] + [(0, 1)]
    sets = [set()]
    for x, y in basis:
        sets.append(sets[-1] | {((s*x) % q, (s*y) % q) for s in range(1, q)})
    assert sets[-1] == set(plane) - {(0, 0)}
    for k in set(v for row in m for v in row):
        diffs = sets[k]
        assert len(diffs) == (q-1)*k
        for a, b in plane[1:]:
            null = [j for j, (x, y) in enumerate(basis) if (a*x + b*y) % q == 0]
            assert len(null) == 1
            counts = Counter((a*x+b*y) % q for x, y in diffs)
            # For a nontrivial character, the q-1 nonzero phases sum to -1.
            assert len({counts[i] for i in range(1, q)}) == 1
            eig = counts[0] - counts[1]
            assert eig == q*(null[0] < k) - k and abs(eig) <= q
    adjacency = {}
    for i in range(r):
        for x, y in plane:
            v = (i, x, y)
            neighbors = {(j, (x+a) % q, (y+b) % q)
                         for j, k in enumerate(m[i]) for a, b in sets[k]}
            assert len(neighbors) == q*q-1 and v not in neighbors
            assert Counter(j for j, _, _ in neighbors) == Counter(
                {j: (q-1)*k for j, k in enumerate(m[i])})
            adjacency[v] = neighbors
    assert all(v in adjacency[w] for v in adjacency for w in adjacency[v])
    # Count components and test bipartiteness by assigning colors on edges.
    colors = {}
    components = 0
    two_colorable = True
    for start in adjacency:
        if start in colors:
            continue
        colors[start] = 0
        components += 1
        pending = [start]
        while pending:
            vertex = pending.pop()
            for u in adjacency[vertex]:
                if u not in colors:
                    colors[u] = 1 - colors[vertex]
                    pending.append(u)
                elif colors[u] == colors[vertex]:
                    two_colorable = False
    return len(adjacency), components, two_colorable


def check_strip(h, rng, real):
    """Scalar strip function, central derivative and commutator on finite tuples."""
    n = len(h)
    scale = rng.uniform(.25, 1)
    t = scale/math.sqrt(n)
    matrix = [[s*scale/n for s in row] for row in h]
    if not real:
        # Unitary diagonal multipliers preserve both scalar bounds.
        phases = [cmath.exp(1j*rng.uniform(-3, 3)) for _ in range(2*n)]
        matrix = [[v*phases[i]*phases[n+j] for j, v in enumerate(row)]
                  for i, row in enumerate(matrix)]
    def size(row):
        return math.sqrt(sum(abs(z)**2 for z in row))
    def norm(rows):
        return size([size(row) for row in rows])
    def value():
        if rng.random() < .18:
            return 0
        return rng.uniform(-1, 1)+(0 if real else 1j*rng.uniform(-1, 1))
    def sample():
        rows = [[value() for _ in range(5)] for _ in range(n)]
        rows[0] = [1, 0, 0, 0, 0]
        if n > 3:
            rows[1] = [0]*5
        a = norm(rows)
        return [[v/a for v in row] for row in rows]
    def apply(rows, power=None):
        out = []
        for row in rows:
            a = size(row)
            def factor(x):
                b = math.log(abs(x)/a)
                return -b if power is None else cmath.exp(power*b)
            out.append([x*factor(x) if x else 0 for x in row])
        return out
    def pair(x, y):
        return sum(a*b for u, v in zip(x, y) for a, b in zip(u, v))
    z, f = sample(), sample()
    def func(w):
        return pair(apply(f, -2j*w), product(matrix, apply(z, 2j*w)))
    for x in (.0, .22, -1.6):
        assert abs(func(x)) <= t+1e-12
        for sign in (-1, 1):
            assert abs(func(x+.5j*sign)) <= 1+1e-12
    tz = product(matrix, z)
    tom = product(matrix, apply(z))
    diff = pair(apply(f), tz)-pair(f, tom)
    eps = 2e-6
    assert abs((func(eps)-func(-eps))/(4j*eps)-diff) <= 1e-8
    assert abs(diff) <= t*math.asinh(1/t)+1e-12
    defect = [[x-y for x, y in zip(u, v)] for u, v in zip(tom, apply(tz))]
    assert norm(defect) <= t*(1+math.asinh(1/t))+1e-12


def main():
    a = [[1, 1], [1, -1]]
    b = kron(a, a)
    c = order_twelve()
    rng = Random(1979)
    for h in (a, b, kron(a, b), c, kron(a, c)):
        for f in (F(1), F(5, 6), F(1, 3)):
            signed(h, f)
    print("PASS 15 exact signed kernels in orders 2, 4, 8, 12, 24")
    kernels = [signed(a, F(1)), signed(a, F(2, 3)), signed(b, F(7, 8)),
               [[F(x, 12) for x in row] for row in ((7, 3, 2), (3, 5, 4), (2, 4, 6))]]
    tests = {(j, q): check_graph(p, q)
             for q in (2, 3, 5, 7, 11) for j, p in enumerate(kernels)}
    print("PASS", len(tests), "exact graph constructions through",
          max(r[0] for r in tests.values()), "vertices")
    # Negative control. For q too small the rounding can split the graph.
    assert tests[2, 2][1] == tests[2, 3][1] == 8
    # Positive control at t = 3/4. The order-two kernel of amplitude one
    # has squared nonconstant spectral norm 1/2 by H^2 = 2I. Mix in 1/3
    # of averaging. At prime 11, rounding is exact and the fiber bound
    # lies below the nonconstant scalar norm of the diluted label matrix.
    assert F(1, 2) < F(3, 4)**2
    assert all(3*x == 2*y + F(1, 4) and (12*x).denominator == 1
               for u, v in zip(kernels[1], kernels[0]) for x, y in zip(u, v))
    assert F(4*11, 11**2 - 1)**2 < F(2, 9) < F(3, 4)**2
    assert tests[1, 11] == (484, 1, False)
    print("PASS small-prime negative controls and exact mixed graph at q=11")
    for h in (a, b, c):
        for real in (False, True):
            for _ in range(24):
                check_strip(h, rng, real)
    print("PASS 144 real and complex strip diagnostics in floating point")


if __name__ == '__main__':
    main()

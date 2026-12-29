#!/usr/bin/env python3
"""Finite diagnostics for Curvature moduli of twisted Hilbert spaces.

Run with Python 3 and assertions enabled. No files or network required.
The forest examples are small signed supports of degree <= 4, not the
large-girth regular graphs of the paper. All coefficients are small Gaussian
integers (exact here), with floating point only for the final log weighting.
The lifting checks use exact rational arithmetic on one real scalar defect.
They do not prove the uniform estimates, graph existence, the minimax and
compactness steps, or any of the infinite-dimensional conclusions.
"""
from fractions import Fraction as F
from itertools import product
from math import log


def matching_charge(pairs, a, b):
    for side in (0, 1):
        assert len({edge[side] for edge in pairs}) == len(pairs)
    return sum(a[i] * b[j] for i, j in pairs)


def forest_case(edges, vectors):
    # Rows 0..3, columns 4..7 for the parent relation. Root each component.
    graph = [[] for _ in range(8)]
    for i, j in edges:
        graph[i].append(4+j)
        graph[4+j].append(i)
    parent = {}
    for root in range(8):
        if root in parent:
            continue
        parent[root] = None
        queue = [root]
        for u in queue:
            for v in graph[u]:
                if v == parent[u]:
                    continue
                assert v not in parent, "cyclic support"
                parent[v] = u
                queue.append(v)

    # Common normalization 5. Take d=4, so exp(-d) is below the first
    # positive coordinate. U is uniform in log scale on [exp(-4),1].
    probs = [1-log(5)/4] + [log((k+1)/k)/4 for k in range(1, 5)]
    assert abs(sum(probs)-1) < 1e-14
    signs = {(i, j): (-1)**(i*j+i+j) for i, j in edges}
    rows = [[i for i, col in edges if col == j] for j in range(4)]
    cols = [[j for row, j in edges if row == i] for i in range(4)]
    observed = [0, 0, 0]
    for a, b in product(vectors, repeat=2):
        f = [x*p for x, p in zip(a, [1, -1, 1j, -1j])]
        z = [x*p for x, p in zip(b, [-1j, 1, 1j, -1])]
        joint = {(i, j): s*f[i]*z[j] for (i, j), s in signs.items()}
        avg, mixed_avg = 0j, 0.0
        for k, prob in enumerate(probs):
            # For t in [k/5,(k+1)/5), nonzero coordinates are heavy iff >k.
            pick = lambda ns, h: min((v for v in ns if h[v] > k),
                                     key=lambda v: (-h[v], v), default=None)
            ri = [pick(ns, a) for ns in rows]
            cj = [pick(ns, b) for ns in cols]
            bt = [sum(signs[i, j]*f[i] for i in ns if a[i] <= k or ri[j] == i)
                  for j, ns in enumerate(rows)]
            ct = [0 if j is None else signs[i, j]*z[j] for i, j in enumerate(cj)]
            raw = sum(bt[j]*z[j]+f[j]*ct[j] for j in range(4))-sum(joint.values())
            reconstructed, mixed = 0j, 0
            pay = [[], [], []]
            for i, j in edges:
                if a[i] <= k and b[j] <= k:
                    continue
                if a[i] <= k or b[j] <= k:
                    mixed += a[i]*b[j]
                    coeff = int(cj[i] == j) if a[i] <= k else int(ri[j] == i)-1
                else:
                    coeff = int(ri[j] == i)+int(cj[i] == j)-1
                    if coeff == 1:
                        pay[0].append((i, j))
                    elif coeff == -1:
                        if parent[4+j] == i:
                            r = ri[j]
                            assert parent[r] == 4+j and a[r] >= a[i]
                            pay[1].append((r, j))
                        else:
                            c = cj[i]
                            assert parent[i] == 4+j and parent[4+c] == i and b[c] >= b[j]
                            pay[2].append((i, c))
                reconstructed += coeff*joint[i, j]
            assert raw == reconstructed  # bilinear, no conjugation
            for index, pairs in enumerate(pay):
                assert matching_charge(pairs, a, b) <= 25
                observed[index] += len(pairs)
            avg += prob*raw/25
            mixed_avg += prob*mixed/25
        assert mixed_avg <= 1+1e-12 and abs(avg) <= 4+1e-12
    return observed


def forests():
    vectors = [v for v in product(range(6), repeat=4) if sum(x*x for x in v) == 25]
    cases = [[(0,0), (0,1), (0,2), (1,1), (2,1), (2,3), (3,3)],
             [(0,0), (1,0), (1,1), (2,2), (2,3), (3,3)]]
    counts = [forest_case(edges, vectors) for edges in cases]
    assert all(sum(column) > 0 for column in zip(*counts))
    # Negative control. On K_7,7 all coordinates equal 1/sqrt(7). All
    # heavy gives K^t=1+1-7, and all light gives zero. The forest fails.
    dense = (7-2)*(1-log(7)/14)
    assert dense > 4
    print(f"Forests: {len(cases)*len(vectors)**2*5} threshold tests, "
          f"all three matching charges exercised. Cyclic control |K|={dense:.5f}.")


def solve(matrix):
    # Eliminate a small augmented Laplacian after one anchor per component.
    n = len(matrix)
    for i in range(n):
        pivot = matrix[i][i]
        assert pivot
        matrix[i] = [x/pivot for x in matrix[i]]
        for k in range(n):
            if k != i:
                matrix[k] = [x-matrix[k][i]*y for x, y in zip(matrix[k], matrix[i])]
    return [row[-1] for row in matrix]


def chain(name, points, edges):
    # W=R x R^2, Q forgets the first coordinate, s(v)=(phi(v),v).
    # All points are divided by 4 and lie in the Euclidean unit ball.
    z = [(F(x, 4), F(y, 4)) for x, y in points]
    def phi(v):
        x, y = v
        return x**3/(x*x+y*y) if x or y else F(0)
    def sub(v, w):
        return v[0]-w[0], v[1]-w[1]
    def norm2(v):
        return v[0]**2+v[1]**2
    assert max(map(norm2, z)) <= 1
    n = len(z)
    ids = range(n)
    def mat(fn):
        return [[fn(i, j) for j in ids] for i in ids]
    def mm(a, b):
        return mat(lambda i, k: sum(a[i][j]*b[j][k] for j in ids))
    w = mat(lambda i, j: F(0))
    for i, j, c in edges:
        assert i != j and c > 0
        w[i][j] = w[j][i] = F(c)
    mass = list(map(sum, w))
    pi = [x/sum(mass) for x in mass]
    # Isolated vertices have zero stationary mass and may be omitted.
    P = mat(lambda i, j: w[i][j]/mass[i] if mass[i] else F(i == j))
    d = mat(lambda i, j: phi(z[i])-phi(z[j])-phi(sub(z[i], z[j])))
    dist = mat(lambda i, j: norm2(sub(z[i], z[j])))
    delta2 = min(dist[i][j] for i in ids for j in range(i))
    assert 0 < delta2 <= 1
    lap = mat(lambda i, j: mass[i] if i == j else -w[i][j])
    for i in ids:
        lap[i].append(sum(w[i][j]*d[i][j] for j in ids))
    seen = set()
    for i in ids:
        if i not in seen:
            lap[i] = [F(i == j) for j in ids]+[F(0)]
            seen.add(i)
            queue = [i]
            for u in queue:
                for v in ids:
                    if w[u][v] and v not in seen:
                        seen.add(v)
                        queue.append(v)
    y = solve(lap)
    u = mat(lambda i, j: d[i][j]-y[i]+y[j])
    assert all(sum(w[i][j]*u[i][j] for j in ids) == 0 for i in ids)
    def pair(a, b):
        return sum(pi[i]*a[i][j]*b[i][j] for i in ids for j in ids)
    # P, A, B track path mass and the first two moments of the sum
    # of unnormalized residuals at a fixed start and end. Thus D*=R D.
    A = mat(lambda i, j: P[i][j]*u[i][j])
    B = mat(lambda i, j: P[i][j]*u[i][j]**2)
    ones = mat(lambda i, j: F(1))
    R2, E = pair(B, ones), pair(P, dist)
    assert E >= delta2 and pair(A, d) == R2
    m, levels = 1, 0
    while True:
        D = pair(A, d)/m
        assert pair(B, ones) == m*R2
        assert pair(P, dist) <= m*E
        assert D*D <= 16*R2/m
        if m*delta2 >= 1:
            break
        PP, AP, PA = mm(P, P), mm(A, P), mm(P, A)
        BP, PB, AA = mm(B, P), mm(P, B), mm(A, A)
        A2 = mat(lambda i, k: AP[i][k]+PA[i][k])
        B2 = mat(lambda i, k: BP[i][k]+PB[i][k]+2*AA[i][k])
        change = D-pair(A2, d)/(2*m)
        # Independently sum the middle vertex in the dyadic defect.
        rhs = F(0)
        for i, j, k in product(ids, repeat=3):
            defect = phi(sub(z[i], z[k]))-phi(sub(z[i], z[j]))-phi(sub(z[j], z[k]))
            path = pi[i]*(A[i][j]*P[j][k]+P[i][j]*A[j][k])
            rhs += path*defect
        assert 2*m*change == rhs
        assert change**2 <= 6*R2*E  # |phi(v)|<=||v|| and three-term Cauchy
        m, levels, P, A, B = 2*m, levels+1, PP, A2, B2
    assert R2 <= (3*levels+4)**2 * E
    print(f"{name}: exact R^2={R2}, E={E}, {levels} dyadic steps.")
    return R2


def lifts():
    z = [(0,0), (2,0), (2,1), (0,2)]
    cycle = [(0,1,1), (1,2,2), (2,3,3), (3,0,4)]
    assert chain("periodic", z, cycle) > 0
    assert chain("aperiodic", z, cycle+[(0,2,2), (1,3,1)]) > 0
    assert chain("two triangles plus isolate", z+[(-1,2), (-2,1), (0,-2)],
                 [(0,1,1), (1,2,2), (2,0,3), (3,4,1), (4,5,4), (5,3,3)]) > 0
    assert chain("tree (zero residual)", z, cycle[:-1]) == 0


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    forests()
    lifts()

#!/usr/bin/env python3
"""Deterministic finite checks for the section bounds in paper.tex. Python 3 standard library.

Checks scalar and vector defects, convex-hull upper witnesses and dual lower
witnesses. It neither evaluates the full block gauge nor proves any limit.
The 'moving' checks cover the choice of a different lift at each t.
"""
import cmath
import math as m
import random

rng = random.Random(21772)
stats = {}


def check(label, lhs, rhs):
    if not (m.isfinite(lhs) and m.isfinite(rhs) and lhs <= rhs + 1e-10 * (1 + rhs)):
        raise ArithmeticError((label, lhs, rhs))
    count, largest = stats.get(label, (0, 0.0))
    stats[label] = count + 1, max(largest, lhs / rhs if rhs else 0.0)


def norm(x):
    return m.sqrt(m.fsum(abs(z) ** 2 for z in x))


def scale(s, x):
    return [s * z for z in x]


def plus(x, y):
    return [v + w for v, w in zip(x, y)]


def lp(a, b):
    return m.log(a / b) if a > b > 0 else 0.0


def phi(x):
    r = norm(x)
    return scale(m.log(r) if r else 0.0, x)


def omega(x):
    r = norm(x)
    return [z * m.log(r / abs(z)) if z else 0.0 for z in x]


def defect(fun, x, h):
    return [a - b - c for a, b, c in zip(fun(plus(x, h)), fun(x), fun(h))]


def phi_check(x, h):
    r = norm(h)
    err = plus(defect(phi, x, h), scale(-lp(norm(x), r), h))
    check("scalar Phi" if len(x) == 1 else "vector Phi", norm(err), 6 * r)


def block(x, h, a):
    r = norm(h)
    L = lp(norm(x), r)
    phi_check(x, h)
    model, excess = [], []
    for z, w in zip(x, h):
        phi_check([z], [w])
        diff = L - lp(abs(z), abs(w))
        model.append(w * diff)
        excess.append(w * max(-diff, 0))
        check("shift envelope", abs(diff - a), a + max(L - 2*a, 0) + max(-diff, 0))
    d = defect(omega, x, h)
    check("block remainder", norm(plus(d, scale(-1, model))), 12 * r)
    check("coordinate excess", norm(excess), r / m.e)
    check("block lift", r + norm(d), r * (L + 13 + 1/m.e))
    if norm(x) and r:
        f, z = scale(1/norm(x), x), scale(1/r, h)
        val = sum(v.conjugate()*w - y.conjugate()*u
                  for v, w, y, u in zip(f, omega(z), omega(f), z))
        check("support functional", abs(val), 1.0)
    return r, L, r + norm(d), r + norm(plus(d, scale(-a, h)))


def experiment(xs, hs, factor=1.0):
    R = norm(map(norm, hs))
    t = R * factor
    if not 0 < R <= t < 1:
        raise ValueError((R, t))
    check("base ball", norm(map(norm, xs)), 1.0)
    check("end ball", norm(norm(plus(x, h)) for x, h in zip(xs, hs)), 1.0)
    A, a = m.log(1/R), 0.5 * m.log(1/t)
    rows = [block(x, h, a) for x, h in zip(xs, hs)]
    for cut, radius in [(A, R), (2*a, t)]:
        check("sum excess", norm(r * max(L-cut, 0) for r, L, _, _ in rows), radius/m.e)
    check("sum lift", norm(row[2] for row in rows), R * (A + 13 + 2/m.e))
    check("moving lift", norm(row[3] for row in rows), t * (a + 13 + 2/m.e))
    # For arbitrary caps, use the same increments and change only the linear correction.
    increments = [defect(omega, x, h) for x, h in zip(xs, hs)]
    for B in (1, 1+a/4, 1+a/2, 1+a, 2+3*a, m.inf):
        shift = min(B-1, a)
        u = norm(norm(h) + norm(plus(d, scale(-shift, h)))
                 for h, d in zip(hs, increments))
        check("budget lift", u/t, 2*a-shift+13+2/m.e)
        check("uniform upper", u/t, max(2*a-B, a)+14+2/m.e)


def finite_trials(complex_field):
    def vector(n):
        def phase():
            return cmath.exp(2j*m.pi*rng.random()) if complex_field else rng.choice((-1, 1))
        return [phase()*10**rng.uniform(-4, 0) if rng.random() > 0.23 else 0 for _ in range(n)]

    u = 1j if complex_field else 1.0
    for s in (0.25, 0.01, 1e-7):
        x, h = [m.sqrt(1-s*s), 0], [0, u*s]
        experiment([x], [h])
        # The second coordinate dual functional gives the leading lower witness.
        ratio = abs(defect(omega, x, h)[1]) / (s*m.log(1/s))
        check("axis dual equality", abs(ratio - 1), 1e-12)
    b = m.sqrt(1 - m.exp(-2))
    experiment([[0.5*u, 0]], [[-0.5*u/m.e, 0.5*b]])  # sharp coordinate excess
    experiment([[u, 0], [0, 0, 0]], [[-u/4/m.e, 0], [0, b/4, 0]])  # sharp sum excess
    experiment([[0.2*u, 0], [0, 0, 0]], [[-0.2*u, 0], [0, 0, 0]])
    for _ in range(160):
        dims = [2, 3, 5, 11, 25]
        xs, hs = [[vector(n) for n in dims] for _ in range(2)]
        for vs, radius in ((xs, rng.uniform(0.1, 0.7)), (hs, 10**rng.uniform(-6, -0.6))):
            c = radius / norm(map(norm, vs))
            vs[:] = [scale(c, v) for v in vs]
        experiment(xs, hs, rng.choice((1, 2, 3)))
    for n in range(2, 8):
        signs = [[1-2*((i >> j) & 1) for j in range(n)] for i in range(2**n)]
        f = scale(1/m.sqrt(n), signs[-1])
        value = abs(sum(w * z for w, z in zip(omega(f), signs[-1])))
        check("opposite support", m.sqrt(n)*m.log(m.sqrt(n)), value)
        for values in (signs, [vector(4) for _ in signs]):
            def energy(mask):
                return m.fsum(norm(plus(x, scale(-1, values[i ^ mask])))**2
                              for i, x in enumerate(values))
            check("Hilbert cube", energy(2**n - 1), sum(energy(1 << j) for j in range(n)))


def lower_constants():
    print("scale             fixed lower (D=2)     moving lower")
    for t in (0.5, 0.37, 0.1001, 2.0**-16, 2.0**-64, 2.0**-480):
        p, q = t.as_integer_ratio()
        n = (2*q)**2 // (p*p)
        k = (2*q+p-1) // p
        if not (n*p*p <= (2*q)**2 < (n+1)*p*p and (k-1)*p < 2*q <= k*p):
            raise ArithmeticError("cube size or subdivision count")
        root, A = m.sqrt(n), m.log(1/t)
        fixed = (m.log(root) - 1 - 2/(t*root))/A
        moving = (m.log(root) - 1)/((1 + k/root)*A)
        for B in (1, max(1, A/4), max(1, A/2), 1+A, m.inf):
            cap_lower = m.log(root) - 1 - 2*B/(t*root)
            all_lower = max(cap_lower, moving*A)
            check("uniform lower", max(A-B, A/2), 2+all_lower)
        check("fixed lower", fixed, 1.0)
        check("moving lower", moving, 0.5)
        print(f"{t:13.6g}     {fixed:12.8f}         {moving:12.8f}")


if __name__ == "__main__":
    for field in (False, True):
        finite_trials(field)
    lower_constants()
    print("check                      count    max lhs/rhs")
    for name, (count, largest) in sorted(stats.items()):
        print(f"{name:25} {count:6}    {largest:.9f}")
    print("Finite diagnostics passed for real and complex inputs.")

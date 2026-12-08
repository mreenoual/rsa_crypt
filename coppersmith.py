"""
#5: Coppersmith known-MSB lattice attack (fpylll LLL), the scalable classical
route for CONTIGUOUS leaks.

Branch-and-prune ingests scattered noisy bits but its beam search collapses as
keys grow (0% recovery at 256-bit primes, see scaleup_out.txt). When the leak
is instead an error-free contiguous block of high bits of p -- the operating
point of a Coppersmith MSB leak -- Coppersmith's method factors N in polynomial
time and keeps working at sizes where the beam search fails. The two are
complementary: branch-and-prune for scattered noisy bits, Coppersmith for a
clean prefix.

Model: p is k-bit; we know its top (k-u) bits, so p = a + x0 with 0 <= x0 < X =
2^u. We find the small root x0 of f(x) = x + a mod p, p | N, via the
Howgrave-Graham lattice, LLL, and exact root extraction.
"""
import math
from fractions import Fraction
from fpylll import IntegerMatrix, LLL
import mpmath

from branch_prune import _random_prime
import random


def _poly_pow_linear(a, i):
    from math import comb
    return [comb(i, l) * (a ** (i - l)) for l in range(i + 1)]


def _poly_gcd_Q(a, b):
    def deg(p):
        d = len(p) - 1
        while d > 0 and p[d] == 0:
            d -= 1
        return d
    def trim(p):
        return p[:deg(p) + 1]
    a = trim([Fraction(c) for c in a])
    b = trim([Fraction(c) for c in b])
    while deg(b) > 0 or b[0] != 0:
        if deg(b) == 0:
            return [Fraction(1)]
        if deg(a) < deg(b):
            a, b = b, a
            continue
        r = a[:]
        while deg(r) >= deg(b) and not (deg(r) == 0 and r[0] == 0):
            dr, db = deg(r), deg(b)
            f = r[dr] / b[db]
            for i in range(db + 1):
                r[dr - db + i] -= f * b[i]
            r = trim(r)
        a, b = b, trim(r)
    return trim(a)


def _int_roots_of(poly_lh, X):
    dens = [c.denominator for c in poly_lh]
    L = 1
    for d in dens:
        L = L * d // math.gcd(L, d)
    ic = [int(c * L) for c in poly_lh]
    while ic and ic[-1] == 0:
        ic.pop()
    if len(ic) < 2:
        return []
    mpmath.mp.dps = max(int(math.log10(X)) + 25, 50)
    try:
        roots = mpmath.polyroots([mpmath.mpf(c) for c in reversed(ic)], maxsteps=500, extraprec=400)
    except Exception:
        return []
    out = []
    for r in roots:
        if abs(mpmath.im(r)) < 1:
            ri = int(mpmath.nint(mpmath.re(r)))
            out.extend([ri - 1, ri, ri + 1])
    return [c for c in out if 0 <= c < X]


def coppersmith_known_msb(N, a, X, m=5, t=3):
    polys = []
    for i in range(m + 1):
        c = _poly_pow_linear(a, i)
        polys.append([v * (N ** (m - i)) for v in c])
    fm = _poly_pow_linear(a, m)
    for j in range(1, t + 1):
        polys.append([0] * j + fm[:])
    w = max(len(p) for p in polys)
    n = len(polys)
    B = IntegerMatrix(n, w)
    for r, pc in enumerate(polys):
        for l in range(w):
            B[r, l] = (pc[l] if l < len(pc) else 0) * (X ** l)
    LLL.reduction(B)

    def un(r):
        return [Fraction(int(B[r, l]) // (X ** l)) for l in range(w)]

    def deg(g):
        d = len(g) - 1
        while d > 0 and g[d] == 0:
            d -= 1
        return d

    cands = set()
    g = un(0)
    for r in range(1, n):
        g = _poly_gcd_Q(g, un(r))
        if 1 <= deg(g) <= 4:
            break
        if deg(g) == 0:
            g = un(r)
    if 1 <= deg(g) <= 4:
        for c in _int_roots_of(g[:deg(g) + 1], X):
            cands.add(c)
    if not cands:
        for c in _int_roots_of(un(0), X):
            cands.add(c)
    for c in cands:
        if a + c > 1 and N % (a + c) == 0:
            return a + c
    return None


def trial(k_bits, known_frac, m=5, t=3, seed=0):
    rng = random.Random(seed)
    p = _random_prime(k_bits, rng)
    q = _random_prime(k_bits, rng)
    N = p * q
    u = k_bits - int(round(known_frac * k_bits))
    if u <= 0:
        return True
    X = 1 << u
    a = (p >> u) << u
    return coppersmith_known_msb(N, a, X, m=m, t=t) == p


if __name__ == "__main__":
    print("Coppersmith MSB leak, real fpylll LLL. Scales where branch-and-prune dies.")
    print("(branch-and-prune: 0% recovery at 256-bit primes, from scaleup_out.txt)\n")
    for (k, frac, m, t) in [(256, 0.60, 5, 3), (256, 0.56, 9, 5), (512, 0.62, 9, 5)]:
        wins = sum(1 for s in range(8) if trial(k, frac, m=m, t=t, seed=400 + s))
        print(f"k={k}-bit primes, know top {int(frac*100)}% of p  ->  {wins}/8 recovered")

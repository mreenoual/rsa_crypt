"""
#4: Full Heninger-Shacham branch-and-prune over all five private-key
components (p, q, d, d_p, d_q).

The two-component version (p, q only) needs about half the bits because the
single relation p*q = N is the only constraint. The full key satisfies four
relations:
    p*q = N
    e*d  = 1 + k  * (N - p - q + 1)
    e*d_p = 1 + k_p * (p - 1)
    e*d_q = 1 + k_q * (q - 1)
For odd e, Hensel lifting these bit by bit leaves exactly TWO choices per bit
(pick p_i; then q_i, d_i, d_p,i, d_q,i are all determined), while KNOWN bits in
any of the five streams prune the search. This redundancy is why Heninger and
Shacham recover a key from a ~0.27 random fraction of its bits instead of ~0.5.

Erasure model (as in the original result): a random beta fraction of bits is
known with certainty; the rest are unknown. Recovery is by hard pruning.
"""
import random
from math import gcd


def _bit(x, i):
    return (x >> i) & 1


def keygen(k_bits, e, seed):
    rng = random.Random(seed)
    def prime():
        from branch_prune import _is_probable_prime
        while True:
            c = rng.getrandbits(k_bits) | (1 << (k_bits - 1)) | 1
            if (c % e) != 1 and _is_probable_prime(c):
                return c
    while True:
        p, q = prime(), prime()
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if gcd(e, phi) == 1:
            break
    d = pow(e, -1, phi)
    dp, dq = d % (p - 1), d % (q - 1)
    k = (e * d - 1) // phi
    kp = (e * dp - 1) // (p - 1)
    kq = (e * dq - 1) // (q - 1)
    return dict(p=p, q=q, N=p * q, e=e, d=d, dp=dp, dq=dq, k=k, kp=kp, kq=kq)


def reveal(val, length, beta, rng):
    return [(_bit(val, i) if rng.random() < beta else None) for i in range(length)]


def reconstruct_hs(N, e, k_bits, known, beam_width=256):
    """known: dict of component -> obs list ({0,1,None}). Try all (k,kp,kq)."""
    for k in range(1, e):
        for kp in range(1, e):
            for kq in range(1, e):
                if _try_triple(N, e, k_bits, known, k, kp, kq, beam_width):
                    return True
    return False


def _try_triple(N, e, k_bits, known, k, kp, kq, beam_width):
    kp_, kq_, kk = kp, kq, k
    # path: (P, Q, D, DP, DQ)
    beam = [(1, 1, 1, 1, 1)]
    kpt = known
    for i in range(1, k_bits):
        nb = []
        bitN_i = _bit(N, i)
        for (P, Q, D, DP, DQ) in beam:
            c1 = bitN_i ^ _bit(P * Q, i)
            for p_i in (0, 1):
                q_i = c1 ^ p_i
                nP = P | (p_i << i)
                nQ = Q | (q_i << i)
                dp_i = _bit(1 - kp_ + kp_ * nP, i) ^ _bit(e * DP, i)
                dq_i = _bit(1 - kq_ + kq_ * nQ, i) ^ _bit(e * DQ, i)
                d_i = _bit(1 + kk * (N + 1) - kk * (nP + nQ), i) ^ _bit(e * D, i)
                # prune against known bits
                if kpt["p"][i] is not None and p_i != kpt["p"][i]:
                    continue
                if kpt["q"][i] is not None and q_i != kpt["q"][i]:
                    continue
                if i < len(kpt["dp"]) and kpt["dp"][i] is not None and dp_i != kpt["dp"][i]:
                    continue
                if i < len(kpt["dq"]) and kpt["dq"][i] is not None and dq_i != kpt["dq"][i]:
                    continue
                if i < len(kpt["d"]) and kpt["d"][i] is not None and d_i != kpt["d"][i]:
                    continue
                nb.append((nP, nQ, D | (d_i << i), DP | (dp_i << i), DQ | (dq_i << i)))
        if not nb:
            return False
        beam = nb[:beam_width]
    return any(P > 1 and N % P == 0 for (P, Q, *_ ) in beam)


def success_rate(k_bits, beta, e=3, n_trials=40, five=True, beam_width=256, base_seed=0):
    wins = 0
    for t in range(n_trials):
        key = keygen(k_bits, e, base_seed + t * 7 + 1)
        rng = random.Random((base_seed + t) * 97 + 3)
        known = {
            "p": reveal(key["p"], k_bits, beta, rng),
            "q": reveal(key["q"], k_bits, beta, rng),
            "d": reveal(key["d"], k_bits, beta, rng) if five else [None] * k_bits,
            "dp": reveal(key["dp"], k_bits, beta, rng) if five else [None] * k_bits,
            "dq": reveal(key["dq"], k_bits, beta, rng) if five else [None] * k_bits,
        }
        if reconstruct_hs(key["N"], e, k_bits, known, beam_width):
            wins += 1
    return wins / n_trials


if __name__ == "__main__":
    K = 48
    print(f"Erasure model, {K}-bit primes, e=3, 40 trials/cell, beam 256")
    print(f"{'beta':>6} | {'p,q only':>9} | {'all 5 (p,q,d,dp,dq)':>20}")
    for beta in [0.25, 0.30, 0.40, 0.50, 0.60]:
        two = success_rate(K, beta, five=False, n_trials=40)
        five = success_rate(K, beta, five=True, n_trials=40)
        print(f"{beta:>6.2f} | {two*100:>8.0f}% | {five*100:>19.0f}%")

"""
#3: Burst-aware branch-and-prune.

The plain reconstructor scores each known bit independently, so it cannot tell
the difference between the TRUE path (whose disagreements with the observations
are the real errors, which cluster) and a WRONG path (whose disagreements fall
at scattered positions). A burst-aware scorer models the error sequence with a
Gilbert-Elliott (2-state) chain, so a clustered disagreement pattern is scored
as more likely than a scattered one -- which is exactly the signature of the
true path when the real errors are bursty.

Each observation stream (p and q) carries its own hidden error state (good /
bad). The path score adds the log-probability of the error-indicator sequence
under the GE transition matrix instead of a flat per-bit penalty.
"""
import math
from branch_prune import make_rsa, observe


def reconstruct_burst(N, k_bits, obs_p, obs_q, beam_width=128, eps=0.10, mean_burst=6):
    b2g = 1.0 / mean_burst
    g2b = (eps * b2g) / (1 - eps) if eps < 1 else 1.0

    def ltrans(prev_bad, e):  # e=1 means mismatch (error/bad)
        if not prev_bad:
            p = g2b if e else (1 - g2b)
        else:
            p = (1 - b2g) if e else b2g
        return math.log(max(p, 1e-12))

    def linit(e):
        if eps <= 0:
            return 0.0 if e == 0 else -40.0
        return math.log(eps if e else (1 - eps))

    def upd(obs_bit, cand_bit, prev_bad, seen, sc):
        if obs_bit is None:
            return sc, prev_bad, seen
        e = 0 if obs_bit == cand_bit else 1
        sc += linit(e) if not seen else ltrans(prev_bad, e)
        return sc, bool(e), True

    # path: (P, Q, score, bad_p, bad_q, seen_p, seen_q)
    s0, bp, sp = upd(obs_p[0], 1, False, False, 0.0)
    s0, bq, sq = upd(obs_q[0], 1, False, False, s0)
    beam = [(1, 1, s0, bp, bq, sp, sq)]

    for i in range(1, k_bits):
        bit_N = (N >> i) & 1
        children = []
        for (P, Q, sc, bdp, bdq, snp, snq) in beam:
            rhs = bit_N ^ (((P * Q) >> i) & 1)
            for p_i in (0, 1):
                q_i = rhs ^ p_i
                sc2, nbp, nsp = upd(obs_p[i], p_i, bdp, snp, sc)
                sc2, nbq, nsq = upd(obs_q[i], q_i, bdq, snq, sc2)
                children.append((P | (p_i << i), Q | (q_i << i), sc2, nbp, nbq, nsp, nsq))
        children.sort(key=lambda t: t[2], reverse=True)
        beam = children[:beam_width]

    return any(P > 1 and N % P == 0 for (P, Q, *_ ) in beam)


def success_rate_burst(k_bits, beta, eps, n_trials=60, beam_width=128,
                        mean_burst=6, base_seed=0, use_burst=True):
    import random
    from branch_prune import reconstruct
    wins = 0
    for t in range(n_trials):
        seed = base_seed + t * 101 + 7
        p, q, N = make_rsa(k_bits, seed)
        rng = random.Random(seed * 13 + 1)
        obs_p, _ = observe(p, k_bits, beta, eps, rng, "clustered", mean_burst)
        obs_q, _ = observe(q, k_bits, beta, eps, rng, "clustered", mean_burst)
        if use_burst:
            ok = reconstruct_burst(N, k_bits, obs_p, obs_q, beam_width, eps, mean_burst)
        else:
            ok = reconstruct(N, k_bits, obs_p, obs_q, beam_width, assumed_eps=max(eps, 0.02))
        wins += ok
    return wins / n_trials


if __name__ == "__main__":
    K, EPS = 64, 0.12
    print(f"Clustered errors (burst 6), eps={EPS}, 64-bit primes, beam 128, 60 trials")
    print(f"{'beta':>6} | {'flat scorer':>11} | {'burst-aware':>11}")
    for beta in [0.45, 0.50, 0.55, 0.60, 0.70, 0.80]:
        flat = success_rate_burst(K, beta, EPS, use_burst=False)
        burst = success_rate_burst(K, beta, EPS, use_burst=True)
        print(f"{beta:>6.2f} | {flat*100:>10.0f}% | {burst*100:>10.0f}%")

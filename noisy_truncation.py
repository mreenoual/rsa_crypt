"""
Novelty (b): can register truncation survive NOISY known bits?

Register truncation fixes the top j bits of the secret. If those bits carry an
error rate epsilon, the truncated circuit searches the wrong subspace. The
reviewer's rescue ideas: (i) try a few candidate offsets (re-run the truncated
circuit for the most-likely prefixes), or (ii) lattice post-processing.

Cost model (RSA-2048; runtime ~ number of exponent bits resolved):
  full circuit        : cost ~ m        (m = |p+q| ~ n/2 ~ 1024)
  truncated, j known  : cost ~ (m - j)  with j = beta * m
  candidate-offset    : try K prefixes  -> cost ~ K * (m - j)

Truncation-with-retries beats the full circuit only if
      K * (m - j) < m      <=>      K < 1 / (1 - beta)     (a SMALL budget).

How many candidates must you try? To have the true error pattern among the K
most-likely prefixes, K must cover the typical set of the error distribution:
      K_needed ~ 2^( j * H(epsilon) ),   H = binary entropy.

So truncation tolerates noise only while  2^(j*H(eps)) <= 1/(1-beta), i.e.
      H(epsilon) <= log2( 1/(1-beta) ) / j
which, for cryptographic j, forces epsilon to be essentially zero. This script
computes the maximum tolerable epsilon vs beta and compares it to the error
rate the ML side channel actually delivers.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = 1024  # |p+q| for RSA-2048


def H(e):
    e = np.clip(e, 1e-12, 1 - 1e-12)
    return -e * np.log2(e) - (1 - e) * np.log2(1 - e)


def max_tolerable_eps(beta, m=M):
    """Largest epsilon with 2^(j*H(eps)) <= 1/(1-beta)."""
    j = max(beta * m, 1.0)
    target = np.log2(1.0 / (1.0 - beta)) / j   # allowed H(eps)
    # invert H on [0, 0.5]
    grid = np.linspace(1e-9, 0.5, 200000)
    hv = H(grid)
    idx = np.searchsorted(hv, target)
    return grid[min(idx, len(grid) - 1)]


betas = np.linspace(0.05, 0.49, 45)   # quantum-relevant window
eps_tol = np.array([max_tolerable_eps(b) for b in betas])

ML_EPS = (0.05, 0.28)  # error range the ML classifier actually delivers

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.semilogy(betas, eps_tol, color="#2b6cb0", lw=2,
            label="max tolerable ε for truncation+retries (RSA-2048)")
ax.axhspan(*ML_EPS, color="#f3d6d6", alpha=0.7)
ax.text(0.27, 0.12, "ε the ML side channel actually delivers (5–28%)",
        color="#8f3030", fontsize=9, ha="center")
ax.set_xlabel("β  (fraction of p+q bits known)")
ax.set_ylabel("error rate ε among known bits (log)")
ax.set_title("Noisy known bits break register truncation\n(tolerable ε is ~10⁻⁴, far below real side-channel noise)")
ax.set_ylim(1e-5, 1)
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig("noisy_truncation.png", dpi=150)

print("beta | max tolerable eps")
for b, e in zip(betas[::8], eps_tol[::8]):
    print(f"{b:.2f} | {e:.2e}")
print(f"\nML side channel delivers eps in {ML_EPS}; tolerable is ~1e-4.")
print("=> candidate-offset retries cannot rescue noisy truncation; it needs near-exact bits.")

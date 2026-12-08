"""
Does Grover ever win on the 'leftover' bits?

Setup: after leakage fixes most of the secret, k unknown bits remain. The
report proposed finishing them with Grover (unstructured search, ~2^(k/2)
quantum iterations vs 2^k classical brute force).

The catch: the leftover bits are NOT unstructured. The p*q = N relation plus
Coppersmith / branch-and-prune solve them in POLYNOMIAL time whenever the
unknown is at most about half the secret (~n/4 bits of p+q for n-bit N). So
the real competitor is structured classical, not brute force.

Two feasibility edges (n = 2048, p+q ~ n/2 = 1024 bits):
  - classical structured solves if  k <= ~n/4 = 512 bits   (polynomial)
  - Grover is feasible if  2^(k/2) is runnable; even a wildly generous
    2^64 iteration budget allows only k <= 128 bits.

"Grover wins" = classical FAILS and Grover is FEASIBLE = (k > 512) and
(k <= 128) = EMPTY. Whatever Grover can reach, structured classical already
solved; wherever classical fails, Grover is hopeless too.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_CLASS = 512     # ~n/4: Coppersmith / branch-and-prune polynomial boundary
K_GROVER = 128    # 2^(k/2) <= 2^64 (very generous quantum iteration budget)

fig, ax = plt.subplots(figsize=(9, 3.4))

ax.barh(1, K_CLASS, color="#2f8f4f", alpha=0.75, height=0.5)
ax.text(K_CLASS + 8, 1, f"classical structured solves (poly)  →  k ≤ {K_CLASS}",
        va="center", fontsize=9, color="#1f5f33")

ax.barh(0, K_GROVER, color="#2b6cb0", alpha=0.8, height=0.5)
ax.text(K_GROVER + 8, 0, f"Grover feasible (2^(k/2) ≤ 2^64)  →  k ≤ {K_GROVER}",
        va="center", fontsize=9, color="#1b4a7a")

ax.axvline(K_CLASS, color="#2f8f4f", ls="--", lw=1)
ax.axvline(K_GROVER, color="#2b6cb0", ls="--", lw=1)

ax.annotate("Grover-only win region = (classical fails) ∩ (Grover feasible) = EMPTY\n"
            "everything Grover reaches, classical already solves faster",
            xy=(0.5, 0.5), xycoords="axes fraction", ha="center", va="center",
            fontsize=9, color="#8f3030",
            bbox=dict(boxstyle="round", fc="#f6e5e5", ec="#b03b3b"))

ax.set_yticks([0, 1])
ax.set_yticklabels(["Grover", "classical\nstructured"])
ax.set_xlim(0, 700)
ax.set_xlabel("leftover unknown bits k  (after leakage)")
ax.set_title("Grover on the leftover bits is dominated from both sides (RSA-2048)")
fig.tight_layout()
fig.savefig("grover_region.png", dpi=150)
print("Saved grover_region.png")
print(f"K_classical={K_CLASS}, K_grover={K_GROVER}: Grover-only win region is empty.")

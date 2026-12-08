"""
Where does side information actually help a QUANTUM attack?

Reviewer point: if you already know ~half the bits of the secret, a purely
classical attack (Coppersmith, or branch-and-prune here) factors N with no
quantum computer at all. So the register-truncation / known-bit idea can only
matter to a quantum attacker in the region BELOW that classical threshold.

This script marks the boundary two ways:
  - theory: Coppersmith factors from ~half the high bits of a prime (beta=0.5)
  - measured: error-free branch-and-prune (bits of both p and q) on 64-bit
    primes, from branch_prune.success_rate

and draws the beta axis split into the classically-solved region (beta >= ~0.5,
quantum offers nothing) and the quantum-relevant window (beta < ~0.5).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Measured error-free branch-and-prune recovery (64-bit primes, beam 128, 60 trials/cell)
beta = [0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60]
classical_success = [0, 0, 12, 37, 68, 93, 100]

COPPERSMITH = 0.5  # classical threshold: ~half the bits known -> polynomial-time factoring

fig, ax = plt.subplots(figsize=(8, 4.8))

# shaded regions
ax.axvspan(0.0, COPPERSMITH, color="#d6ecd6", alpha=0.7, zorder=0)
ax.axvspan(COPPERSMITH, 1.0, color="#f3d6d6", alpha=0.7, zorder=0)

# measured classical curve
ax.plot(beta, classical_success, marker="o", color="#2b6cb0", lw=2,
        label="classical recovery (branch-and-prune, error-free)")

ax.axvline(COPPERSMITH, color="#b03b3b", ls="--", lw=1.5)
ax.text(COPPERSMITH + 0.005, 8, "Coppersmith threshold\n(~half the bits -> classical break)",
        color="#b03b3b", fontsize=8, va="bottom")

# region labels
ax.text(0.25, 88, "QUANTUM-RELEVANT\nwindow\n(known bits can only\nhelp a quantum attack here)",
        ha="center", va="center", fontsize=9, color="#2f6f2f", weight="bold")
ax.text(0.75, 50, "CLASSICALLY SOLVED\n(Coppersmith / branch-and-prune\nalready factor N — no quantum needed)",
        ha="center", va="center", fontsize=9, color="#8f3030", weight="bold")

ax.set_xlim(0.0, 1.0)
ax.set_ylim(0, 103)
ax.set_xlabel("β  (fraction of key bits known from side information)")
ax.set_ylabel("classical key-recovery success (%)")
ax.set_title("Where side information actually matters for a quantum RSA attack")
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("beta_regions.png", dpi=150)
print("Saved beta_regions.png")
print("Classical recovery reaches 68% at beta=0.50 and 100% by beta=0.60;")
print("the quantum-relevant window is therefore beta < ~0.5.")

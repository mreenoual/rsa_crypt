"""
Leakage-budget analysis for RSA-2048: how far do leaked bits actually pull
the quantum cost down?

Model (register truncation / Ekera-Hastad short discrete log):
  - N is n = 2048 bits; the short secret (p+q) is ~n/2 bits.
  - Known fraction f of that secret shortens the EXPONENT the circuit must
    resolve, so the number of controlled modular multiplications (Toffoli
    count / runtime) scales ~ (1 - f).
  - The n-bit modular-arithmetic WORK register is untouched by leaked bits.

Published anchors (same physical assumptions, Gidney 2025 / Gidney+Ekera 2019):
  - physical qubits for RSA-2048: ~1e9 (2012), 2e7 (2019), <1e6 (2025)
  - logical-qubit floor: ~(0.5+eps)*n  (CFS24 = May-Schlieper + Ekera), ~1025
  Both are set by arithmetic + fault-tolerance overhead, NOT by side info:
  the 20M->1M drop came from better arithmetic and error correction.

Conclusion the chart shows:
  - Physical / logical QUBIT COUNT is flat vs leaked bits -> leakage never
    brings RSA-2048 into the 1e4-1e5 "near-term" band.
  - What leakage buys is RUNTIME (Toffoli count), and only up to ~2x, because
    beyond f ~ 0.5 the key is already classically factorable.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n = 2048
logical_floor = int((0.5) * n)        # ~(0.5+eps)n, CFS24 / Gidney 2025
phys_2025 = 1e6                        # "< 1 million", Gidney 2025
phys_2019 = 2e7                        # 20 million, Gidney+Ekera 2019
NEAR_TERM = (1e4, 1e5)                 # reviewer's target band
CLASSICAL = 0.5                        # f >= ~0.5 -> classically factorable

f = np.linspace(0, 1, 200)            # fraction of p+q bits known
runtime_rel = (1 - f)                 # Toffoli count / runtime, relative

fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4.6))

# ---- Panel A: qubit count vs leaked bits ----
axA.axhspan(*NEAR_TERM, color="#d6ecd6", alpha=0.6, label="near-term target (1e4-1e5)")
axA.axhline(phys_2025, color="#b03b3b", lw=2, label="physical qubits, RSA-2048 (<1M, Gidney 2025)")
axA.axhline(phys_2019, color="#b03b3b", lw=1, ls=":", alpha=0.6, label="physical qubits (20M, 2019)")
axA.axhline(logical_floor, color="#2b6cb0", lw=2, label=f"logical-qubit floor (~0.5n = {logical_floor})")
axA.axvspan(CLASSICAL, 1.0, color="#f3d6d6", alpha=0.5)
axA.text(0.75, 3e6, "classically\nfactorable", ha="center", fontsize=8, color="#8f3030")
axA.set_yscale("log")
axA.set_xlim(0, 1)
axA.set_ylim(3e3, 1e8)
axA.set_xlabel("fraction of p+q bits leaked (f)")
axA.set_ylabel("qubits (log scale)")
axA.set_title("Qubit count is flat in leaked bits\n(set by n-bit arithmetic + fault tolerance)")
axA.legend(fontsize=7, loc="upper right")
axA.grid(alpha=0.25, which="both")

# ---- Panel B: what leakage actually buys (runtime) ----
axB.plot(f, runtime_rel, color="#2b6cb0", lw=2, label="Toffoli count / runtime (relative)")
axB.axvspan(CLASSICAL, 1.0, color="#f3d6d6", alpha=0.5)
axB.axvline(CLASSICAL, color="#b03b3b", ls="--", lw=1.2)
axB.text(0.52, 0.8, "classically\nfactorable\n(f ≥ 0.5)", fontsize=8, color="#8f3030", va="top")
axB.scatter([0.5], [0.5], color="#b03b3b", zorder=5)
axB.annotate("at most ~2× runtime saving\nbefore classical takes over",
             xy=(0.5, 0.5), xytext=(0.12, 0.28), fontsize=8,
             arrowprops=dict(arrowstyle="->", color="#444"))
axB.set_xlim(0, 1)
axB.set_ylim(0, 1.03)
axB.set_xlabel("fraction of p+q bits leaked (f)")
axB.set_ylabel("relative quantum runtime")
axB.set_title("What leakage buys is runtime, not qubits\n(and only within the f < 0.5 window)")
axB.legend(fontsize=8, loc="upper right")
axB.grid(alpha=0.25)

fig.tight_layout()
fig.savefig("leakage_budget.png", dpi=150)
print("Saved leakage_budget.png")
print(f"logical floor ~{logical_floor} qubits; physical <1e6; near-term band {NEAR_TERM}")
print("Leakage reduces runtime by at most ~2x (within f<0.5); qubit count unchanged.")

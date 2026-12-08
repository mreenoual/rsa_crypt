# Breaking RSA with Side Information

Code for the project studying how known/leaked key bits change the cost of
breaking RSA, classically and quantumly, on a single "side-information" axis
parameterised by the known-bit fraction β and the error rate ε.

## Setup

```
pip install numpy scikit-learn matplotlib joblib scipy
pip install torch                 # for train_cnn.py
pip install qrisp                 # for rsa_instances.py, shor_truncation.py
pip install fpylll mpmath         # for coppersmith.py
pip install h5py                  # for sca_real.py (real traces)
```

## Side-channel ML pipeline

| File | What it does |
|---|---|
| `simulate_leakage.py` | Synthetic power-trace simulator for square-and-multiply (Hamming-weight + Gaussian noise). |
| `train_classifier.py` | Bit classifier (scikit-learn MLP), profiled split by key. |
| `train_cnn.py` | 1-D CNN variant (PyTorch), whole-trace input. |
| `train_and_save.py` | Trains the classifier and writes `model.joblib`. |
| `analyze.py` | β/ε confidence-threshold sweep + neighbouring-bit error-correlation test. |
| `calibrate.py` | Confidence calibration (temperature scaling, ECE, reliability diagram). |

## Classical reconstruction

| File | What it does |
|---|---|
| `branch_prune.py` | Heninger–Shacham branch-and-prune (p, q); scattered-vs-clustered error experiment. |
| `burst_prune.py` | Burst-aware (Gilbert–Elliott) reconstructor that exploits clustered errors. |
| `hs_full.py` | Full five-component Heninger–Shacham (p, q, d, dₚ, dq); recovers from ~25% of bits. |
| `coppersmith.py` | Coppersmith known-MSB lattice attack (fpylll); scales to 256-bit primes. |
| `plot_threshold.py` | Recovery-vs-β sweep, scattered vs clustered (figure). |
| `ml_on_instances.py` | Full ML + branch-and-prune pipeline on the 10 toy RSA instances. |

## Quantum side

| File | What it does |
|---|---|
| `rsa_instances.py` | Shor factoring of 10 toy moduli via Qrisp (real statevector). |
| `shor_truncation.py` | Register-truncation cost study on Qrisp order-finding. |
| `region_analysis.py` | The β < 0.5 quantum-relevant window (figure). |
| `leakage_budget.py` | RSA-2048 leakage-budget analysis: qubits vs runtime vs leaked bits (figure). |
| `grover_region.py` | Shows the Grover "leftover" idea is dominated (figure). |
| `noisy_truncation.py` | Tolerable error rate for register truncation (figure). |

## Real traces

| File | What it does |
|---|---|
| `sca_real.py` | Real SPA key recovery on the public SPA-GPT F429 RSA trace (99.8% gap accuracy). |

The `.h5` trace files are **not** included (hundreds of MB, and not ours to
redistribute). Download `5-F429_RSA.h5` from
`artifacts.iacr.org/tches/2024/a24` and place it next to `sca_real.py`.

## Key results

- Classifier recovers ~72% of key bits per trace; confidence is well-calibrated (ECE < 2%).
- Side-channel errors are **correlated** across neighbouring bits (~1.7× independence).
- A **burst-aware** reconstructor exploits this: clustered-error recovery at β = 0.70 rises from 32% to 77%.
- **Five-component** Heninger–Shacham recovers from ~25% of bits vs ~50% for p, q alone.
- The quantum-relevant region is **β < 0.5**; above it the key is classically factorable.
- Leaked bits cut quantum **runtime (≤ ~2×)**, not qubit count; truncation needs near-exact bits.
- **Real SPA** recovers an unprotected F429 key at 99.8% gap accuracy.

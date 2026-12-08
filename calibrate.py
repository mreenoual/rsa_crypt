"""
#2: Calibrate the classifier's confidence.

The whole beta/epsilon axis assumes the model's confidence is honest: when we
keep bits with confidence >= tau, we assume the error rate among them is ~1-tau.
A raw MLP/CNN is typically OVERCONFIDENT, so the real error is worse than the
confidence implies, and every (beta, epsilon) point we reported is optimistic.

Temperature scaling fits a single scalar T on a held-out calibration split and
rescales the probabilities p -> sigmoid(logit(p)/T). It is the standard,
minimal fix. We report:
  - Expected Calibration Error (ECE) before vs after
  - the beta/epsilon curve with raw vs calibrated confidence (the honest one)
  - a reliability table (confidence bin -> actual accuracy)
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate_leakage import generate_dataset


def split_by_key(key_id, fracs, seed=0):
    keys = np.unique(key_id)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n = len(keys)
    a = int(fracs[0] * n)
    b = int((fracs[0] + fracs[1]) * n)
    return set(keys[:a]), set(keys[a:b]), set(keys[b:])


def ece(conf, correct, n_bins=12):
    """Expected calibration error."""
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e, total = 0.0, len(conf)
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / total) * abs(conf[m].mean() - correct[m].mean())
    return e


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_T(p1, T):
    return 1 / (1 + np.exp(-logit(p1) / T))


def fit_temperature(p1_cal, y_cal):
    best_T, best_nll = 1.0, 1e18
    for T in np.linspace(0.3, 6.0, 200):
        p = apply_T(p1_cal, T)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T


def beta_eps_table(conf, correct, taus):
    rows = []
    for tau in taus:
        keep = conf >= tau
        beta = keep.mean()
        eps = (1 - correct[keep].mean()) if keep.sum() else float("nan")
        rows.append((tau, beta, eps))
    return rows


if __name__ == "__main__":
    X, y, key_id, bit_pos = generate_dataset(n_keys=900, n_bits=64, noise_std=0.15, seed=3)
    tr, cal, te = split_by_key(key_id, (0.55, 0.2, 0.25), seed=3)
    m_tr = np.isin(key_id, list(tr)); m_cal = np.isin(key_id, list(cal)); m_te = np.isin(key_id, list(te))

    scaler = StandardScaler().fit(X[m_tr])
    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=3).fit(scaler.transform(X[m_tr]), y[m_tr])

    p1_cal = clf.predict_proba(scaler.transform(X[m_cal]))[:, 1]
    p1_te = clf.predict_proba(scaler.transform(X[m_te]))[:, 1]
    y_te = y[m_te]

    T = fit_temperature(p1_cal, y[m_cal])
    p1_te_cal = apply_T(p1_te, T)

    # confidence + correctness for raw and calibrated
    def conf_correct(p1):
        pred = (p1 >= 0.5).astype(int)
        conf = np.maximum(p1, 1 - p1)
        correct = (pred == y_te).astype(float)
        return conf, correct

    c_raw, ok_raw = conf_correct(p1_te)
    c_cal, ok_cal = conf_correct(p1_te_cal)

    print(f"Fitted temperature T = {T:.2f}  (T>1 means the raw model was overconfident)\n")
    print(f"ECE  raw        = {ece(c_raw, ok_raw)*100:.2f}%")
    print(f"ECE  calibrated = {ece(c_cal, ok_cal)*100:.2f}%\n")

    taus = [0.70, 0.80, 0.90, 0.95, 0.99]
    print("beta/epsilon at each confidence threshold (actual error among kept bits):")
    print(f"{'tau':>5} | {'raw beta':>8} {'raw eps':>8} | {'cal beta':>8} {'cal eps':>8}")
    raw_rows = beta_eps_table(c_raw, ok_raw, taus)
    cal_rows = beta_eps_table(c_cal, ok_cal, taus)
    for (t, br, er), (_, bc, ec) in zip(raw_rows, cal_rows):
        print(f"{t:>5.2f} | {br:>8.3f} {er:>8.3f} | {bc:>8.3f} {ec:>8.3f}")

    # reliability diagram
    bins = np.linspace(0.5, 1.0, 13)
    centers = (bins[:-1] + bins[1:]) / 2
    def rel(conf, ok):
        acc = []
        for i in range(len(bins) - 1):
            m = (conf >= bins[i]) & (conf <= bins[i + 1])
            acc.append(ok[m].mean() if m.sum() else np.nan)
        return np.array(acc)
    plt.figure(figsize=(6, 5))
    plt.plot([0.5, 1], [0.5, 1], "k--", alpha=0.6, label="perfect calibration")
    plt.plot(centers, rel(c_raw, ok_raw), "o-", color="#b03b3b", label=f"raw (ECE {ece(c_raw,ok_raw)*100:.1f}%)")
    plt.plot(centers, rel(c_cal, ok_cal), "s-", color="#2b6cb0", label=f"calibrated (ECE {ece(c_cal,ok_cal)*100:.1f}%, T={T:.2f})")
    plt.xlabel("model confidence"); plt.ylabel("actual accuracy")
    plt.title("Confidence calibration (reliability diagram)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("calibration_reliability.png", dpi=150)
    print("\nSaved calibration_reliability.png")

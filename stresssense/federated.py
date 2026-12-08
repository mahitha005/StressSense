"""Privacy-preserving federated training of the stress forecaster.

Each simulated student device holds its OWN data and trains a small neural network
locally. Only model weight updates are sent to the server, which averages them (FedAvg).
Optional Differential Privacy (DP-FedAvg, McMahan et al. 2018): each client's update is
clipped to a max L2 norm, and Gaussian noise is added to the aggregate, so the server
cannot reconstruct any single student's data.

Implemented in NumPy so it runs anywhere; the same client/server logic maps directly
onto the Flower framework (NumPyClient.fit -> local_train, strategy -> aggregate).
"""
import numpy as np

# Silence spurious matmul FP warnings from numpy + macOS Accelerate (results are finite)
np.seterr(divide="ignore", over="ignore", invalid="ignore")

from .features import build_training_set
from .synth_data import simulate_cohort


# ---------- tiny MLP (1 hidden layer) in NumPy ----------
def init_params(n_in, n_hidden=16, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)), np.zeros(n_hidden),
            rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)), np.zeros(1)]


def predict(params, X):
    W1, b1, W2, b2 = params
    return (np.maximum(X @ W1 + b1, 0) @ W2 + b2).ravel()


def _grads(params, X, y):
    W1, b1, W2, b2 = params
    z = X @ W1 + b1
    h = np.maximum(z, 0)
    err = (h @ W2 + b2).ravel() - y
    n = len(y)
    dout = (2 / n) * err[:, None]
    dW2, db2 = h.T @ dout, dout.sum(0)
    dh = (dout @ W2.T) * (z > 0)
    return [X.T @ dh, dh.sum(0), dW2, db2]


def local_train(params, X, y, epochs=2, lr=0.01, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    p = [w.copy() for w in params]
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            b = idx[s:s + batch]
            p = [w - lr * g for w, g in zip(p, _grads(p, X[b], y[b]))]
    return p


def _flat(ws):
    return np.concatenate([w.ravel() for w in ws])


def _unflat(vec, like):
    out, i = [], 0
    for w in like:
        out.append(vec[i:i + w.size].reshape(w.shape))
        i += w.size
    return out


def aggregate(global_params, client_params, sizes, clip=None, noise_mult=0.0, rng=None):
    """FedAvg with optional DP: clip each client's update, average, add Gaussian noise."""
    g = _flat(global_params)
    updates = [_flat(cp) - g for cp in client_params]
    if clip:
        updates = [u * min(1.0, clip / (np.linalg.norm(u) + 1e-12)) for u in updates]
        avg = np.mean(updates, axis=0)            # equal weighting for DP sensitivity bound
        if noise_mult > 0:
            rng = rng or np.random.default_rng()
            avg = avg + rng.normal(0, noise_mult * clip / len(updates), size=avg.shape)
    else:
        w = np.array(sizes, dtype=float) / sum(sizes)
        avg = np.sum([wi * u for wi, u in zip(w, updates)], axis=0)
    return _unflat(g + avg, global_params)


def federated_scaler(client_X):
    """Global feature mean/std computed from per-client sums only (no raw data shared)."""
    n = sum(len(X) for X in client_X)
    s = sum(X.sum(0) for X in client_X)
    ss = sum((X ** 2).sum(0) for X in client_X)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-8))
    return mean, std


def run_simulation(n_clients=50, n_test=10, rounds=30, local_epochs=5, lr=0.05,
                   dp=False, clip=1.0, noise_mult=1.0, seed=0, callback=None):
    """Return list of {round, mae} on held-out students."""
    daily, events = simulate_cohort(n_clients + n_test, n_days=120)
    X, y, g = build_training_set(daily, events)
    X = X.values.astype(float)
    clients = [(X[g == c], y[g == c]) for c in range(n_clients)]
    te = g >= n_clients
    mean, std = federated_scaler([c[0] for c in clients])
    norm = lambda A: (A - mean) / std
    y_scale = 100.0

    rng = np.random.default_rng(seed)
    params = init_params(X.shape[1], seed=seed)
    history = []
    for r in range(1, rounds + 1):
        locals_ = [local_train(params, norm(cx), cy / y_scale, local_epochs, lr, seed=seed + r * 100 + i)
                   for i, (cx, cy) in enumerate(clients)]
        params = aggregate(params, locals_, [len(cy) for _, cy in clients],
                           clip=clip if dp else None, noise_mult=noise_mult if dp else 0.0, rng=rng)
        pred = np.clip(predict(params, norm(X[te])) * y_scale, 0, 100)
        mae = float(np.mean(np.abs(pred - y[te])))
        history.append({"round": r, "mae": mae})
        if callback:
            callback(r, mae)
    return history


def epsilon_estimate(noise_mult, rounds, delta=1e-5):
    """(epsilon, delta) client-level privacy via Renyi-DP accounting of the Gaussian mechanism
    with full client participation each round: RDP(a) = rounds * a / (2 sigma^2),
    epsilon = min_a [RDP(a) + log(1/delta) / (a - 1)]."""
    if noise_mult <= 0:
        return float("inf")
    alphas = np.concatenate([np.linspace(1.1, 10, 90), np.arange(11, 257)])
    eps = rounds * alphas / (2 * noise_mult ** 2) + np.log(1 / delta) / (alphas - 1)
    return float(eps.min())

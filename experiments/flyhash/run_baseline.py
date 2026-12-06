"""Day-1 grid of README §3.3: FlyHash vs LSH on MNIST, mAP over 50 trials.

Usage:  python run_baseline.py [--trials 50]
Writes results/baseline.json next to this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from evaluate import hash_ranking, mean_average_precision, self_check, true_neighbors
from flyhash import fly_activations, fly_hash, lsh_hash, top_k_tags

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "raw" / "mnist_784.npz"
N_DB, N_Q, FRAC, P = 10_000, 1_000, 0.02, 0.1
KS = (2, 4, 8, 16, 32)


def load_mnist() -> np.ndarray:
    """First 10,000 MNIST rows, each vector minus its own mean (README §2 point 1)."""
    X = np.load(DATA)["X"][:N_DB].astype(np.float64)
    return X - X.mean(axis=1, keepdims=True)


def run_trial(X: np.ndarray, t: int) -> dict:
    queries = np.random.default_rng(t).choice(len(X), N_Q, replace=False)
    truth = true_neighbors(X, queries, FRAC)
    R = truth.shape[1]

    def score(H) -> tuple[float, float]:
        pred = hash_ranking(H, queries, R, seed=t)
        return mean_average_precision(pred, truth, "R"), mean_average_precision(pred, truth, "hits")

    A10 = fly_activations(X, 10 * X.shape[1], P, seed=t)  # m = 10d, reused across k
    out = {k: {} for k in KS}
    for k in KS:
        hashes = {
            "lsh_bin": lsh_hash(X, k, seed=t, binary=True),
            "lsh_val": lsh_hash(X, k, seed=t, binary=False),
            "fly10d_bin": top_k_tags(A10, k, binary=True),
            "fly10d_val": top_k_tags(A10, k, binary=False),
            "fly20k_bin": fly_hash(X, 20 * k, P, k, seed=t, binary=True),
            "fly20k_val": fly_hash(X, 20 * k, P, k, seed=t, binary=False),
        }
        for name, H in hashes.items():
            out[k][name], out[k][name + "@hits"] = score(H)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    trials = ap.parse_args().trials
    self_check()
    X = load_mnist()
    per_trial = []
    for t in range(trials):
        t0 = time.time()
        per_trial.append(run_trial(X, t))
        r = per_trial[-1][4]
        print(f"trial {t}: k=4 lsh_bin {r['lsh_bin']:.3f}/{r['lsh_bin@hits']:.3f} "
              f"fly10d_bin {r['fly10d_bin']:.3f}/{r['fly10d_bin@hits']:.3f} "
              f"({time.time() - t0:.1f}s)", flush=True)
    methods = list(per_trial[0][KS[0]])
    summary = {str(k): {m: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if trials > 1 else 0.0,
                            "trials": v}
                        for m in methods for v in [[tr[k][m] for tr in per_trial]]}
               for k in KS}
    result = {
        "config": {"dataset": "mnist_784 (OpenML v1), first 10,000 rows", "n_db": N_DB, "n_queries": N_Q,
                   "true_neighbor_frac": FRAC, "p": P, "ks": list(KS), "trials": trials,
                   "preprocess": "x - mean(x) per vector",
                   "ground_truth": "Euclidean on preprocessed vectors; query excluded from both rankings",
                   "ties": "random tie-break, seed = trial",
                   "map_norm": "plain keys: AP / R (first pass); '@hits' keys: AP / hits retrieved (debug round)"},
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()},
        "map": summary,
    }
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "baseline.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
    for k in KS:
        print(k, "  ".join(f"{m} {100 * summary[str(k)][m]['mean']:.1f}±{100 * summary[str(k)][m]['std']:.1f}"
                           for m in methods))


if __name__ == "__main__":
    main()

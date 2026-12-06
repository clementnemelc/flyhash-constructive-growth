"""Fourth round, README §7.9: start from a statistical model (k-means templates), then grow.

Usage:  python supplement4.py init --seed 0          # 512 k-means and 512 competitive-learning templates
        python supplement4.py grow --group H2 --seed 0  # H1 | H2 | H3, from 512 to 3,920 cells
        python supplement4.py summary                # H0 and the §7.9 comparisons -> results/supplement4.json
        python supplement4.py --check                # self-checks only
H0 is k-means at every checkpoint, K or K_norm, whichever is higher on the growth
queries (mean over seeds). Its numbers come from results/supplement3_data.json: the
same code and seeds; `init` checks that the 512-centre run reproduces it bit for bit.
H1/H2 start from those 512 k-means templates, H3 from 512 templates learnt by a
local competitive rule; all grow with grow.run_growth(W0=...) (normalised, only
dmap > 0 accepted, stop after 3 empty steps).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from grow import RESULTS, load, self_check as grow_check, run_growth, setup
from supplement3 import kmeans_templates, self_check as s3_check, sparse_and_dense, sparsify, train_rows

SEEDS = range(10)
M0 = 512
CKPTS = (512, 1024, 2048, 3920)
H = {"H1": ("K", ("R0",)), "H2": ("K", ("R0", "R11")), "H3": ("L", ("R0", "R11"))}
OUT = RESULTS.parent


def competitive(X, rng, m=M0, epochs=3, eta=(0.05, 0.001), check=1000):
    """Winner-take-all competitive learning on unit vectors: only the template with the largest
    dot product moves, w <- w + eta (x - w), then back to unit length. eta falls linearly."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    T = np.array(X[rng.choice(len(X), m, replace=False)])
    n, t = epochs * len(X), 0
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            j = int(np.argmax(T @ X[i]))
            lr = eta[0] + (eta[1] - eta[0]) * t / (n - 1)
            before = T.copy() if t < check else None
            w = T[j] + lr * (X[i] - T[j])
            T[j] = w / np.linalg.norm(w)
            if before is not None:
                assert set(np.flatnonzero((before != T).any(1))) <= {j}, "an update moved a non-winner"
            t += 1
    assert np.abs(np.linalg.norm(T, axis=1) - 1).max() < 1e-6, "a template is not unit length"
    return T


def w_path(kind, seed):
    return RESULTS / "W" / f"H_{kind}_s{seed}.npz"


def init_stage(seed):
    Xraw, rowsum, Xc, Xext = load()
    sets = setup(seed, Xc, Xext)
    Xtr = train_rows()
    WK = kmeans_templates(Xtr, M0, seed)
    ref = json.loads((OUT / "supplement3_data.json").read_text(encoding="utf-8"))
    for norm, g in ((False, "K"), (True, "K_norm")):
        got = sparse_and_dense(WK, Xraw, rowsum, sets, seed, norm, dense=False)["topk"]["map"]
        assert got == ref[g][str(seed)][str(M0)]["topk"]["map"], f"{g} s{seed}: k-means 512 does not reproduce round 3"
    WL = sparsify(competitive(Xtr, np.random.default_rng([seed, 22])))
    (RESULTS / "W").mkdir(parents=True, exist_ok=True)
    for kind, W in (("K", WK), ("L", WL)):
        np.savez_compressed(w_path(kind, seed), W=W.astype(np.int8))
    print(f"init s{seed} ok", flush=True)


def grow_stage(group, seed):
    import time
    Xraw, rowsum, Xc, Xext = load()
    kind, pool = H[group]
    W0 = np.load(w_path(kind, seed))["W"].astype(np.float64)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)
    res = run_growth(group, seed, Xraw, rowsum, Xc, Xext, log, W0=W0, pool_sources=pool, checkpoints=CKPTS)
    res["seconds"] = time.time() - t0
    with open(RESULTS / f"{group}_s{seed}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def summary_stage():
    D = json.loads((OUT / "supplement3_data.json").read_text(encoding="utf-8"))
    run = {g: [json.loads((RESULTS / f"{g}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS] for g in H}
    for g in ("H1", "H2"):  # §7.9 check 1: same start as H0's normalised 512 centres
        for s in SEEDS:
            assert run[g][s]["checkpoints"][0]["map"] == D["K_norm"][str(s)][str(M0)]["topk"]["map"], (g, s)
    h0 = {}
    for m in CKPTS:
        v = max(("K", "K_norm"), key=lambda k: np.mean([D[k][str(s)][str(m)]["topk"]["grow"]["map"] for s in SEEDS]))
        h0[m] = {"variant": v, "seeds": [{k: D[v][str(s)][str(m)]["topk"][k] for k in ("map", "p200", "ext")}
                                          for s in SEEDS]}
    out = {"H0": h0, "K_norm_512": [D["K_norm"][str(s)][str(M0)]["topk"]["map"] for s in SEEDS],
           "ITQ96": [{k: D["ITQ96"][str(s)][k] for k in ("map", "p200", "ext")} for s in SEEDS]}
    for g in H:
        out[g] = [{"m_stop": r["m_stop"], "seconds": r["seconds"],
                   "checkpoints": [{k: c[k] for k in ("m", "map", "p200", "ext", "sources", "exc", "inh")}
                                   for c in r["checkpoints"]],
                   "at_stop": r.get("at_stop") and {k: r["at_stop"][k] for k in ("m", "map", "p200", "ext", "sources")}}
                  for r in run[g]]
    with open(OUT / "supplement4.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print("written", OUT / "supplement4.json")


def self_check():
    rng = np.random.default_rng(0)
    T = competitive(rng.standard_normal((400, 20)), np.random.default_rng(1), m=8, epochs=2, check=800)
    assert T.shape == (8, 20)
    W = sparsify(rng.standard_normal((5, 784)))
    assert ((W != 0).sum(1) == 78).all() and set(np.unique(W)) <= {-1.0, 0.0, 1.0}
    s3_check()


def main():
    self_check()
    a = sys.argv[1:]
    if not a or a[0] == "--check":
        Xraw, rowsum, _, _ = load()
        grow_check(Xraw, rowsum)  # round-3 normalisation checks (incremental == scratch, mean 0 / std 1)
        print("supplement4 self-check ok")
        return
    opt = dict(zip(a[1::2], a[2::2]))
    if a[0] == "init":
        init_stage(int(opt["--seed"]))
    elif a[0] == "grow":
        grow_stage(opt["--group"], int(opt["--seed"]))
    else:
        summary_stage()


if __name__ == "__main__":
    main()

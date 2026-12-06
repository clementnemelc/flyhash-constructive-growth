"""Third round, README §7.8: per-cell normalisation (N) and data-dependent controls (S4).

Usage:  python supplement3.py data     # A_norm, K, K_norm, ITQ96 -> results/supplement3_data.json
        python supplement3.py grown    # E, E_norm (+ C/D/D_FN_norm checks) -> results/supplement3_grown.json
        python supplement3.py --check  # ITQ and normalisation self-checks only
Every method is scored on the growth queries (used only to pick representatives,
§6.1), the evaluation queries and the outside-database queries. Equal bits: a
top-8 tag over m cells counts 8 * ceil(log2 m) bits; dense codes and ITQ use 96.
k-means and ITQ train on MNIST rows 10,000-59,999 (not in the database).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evaluate import hash_ranking
from grow import (CHECKPOINTS, FANIN, N_EXT, RESULTS, activations, cell_stats, load, score,
                  setup, topk_scratch, topk_tags)
from run_baseline import DATA, N_DB

SEEDS = range(10)
M = 3920
BITS = 96
ITQ_ITERS = 50
OUT = RESULTS.parent


def three(seed, H, Hq, sets):
    """Scores of database codes H (and outside-query codes Hq) on the three query sets."""
    gq, g_truth, eq, e_truth, (_, _, q_truth) = sets
    R = e_truth.shape[1]
    return {"grow": score(hash_ranking(H, gq, R, seed), g_truth),
            **score(hash_ranking(H, eq, R, seed), e_truth),
            "ext": score(hash_ranking(H, None, R, seed, Hq=Hq), q_truth)}


def sparse_and_dense(W, Xraw, rowsum, sets, seed, norm, dense=True):
    """Top-8 tags and (optionally) the 96-cell dense code (activation > own mean when norm)."""
    Xq, rq, _ = sets[4]
    st = cell_stats(activations(Xraw, rowsum, W)) if norm else None
    out = {"topk": three(seed, topk_tags(topk_scratch(Xraw, rowsum, W, stats=st)[0]),
                         topk_tags(topk_scratch(Xq, rq, W, stats=st)[0]), sets)}
    if dense:
        cells = np.random.default_rng([seed, 7]).choice(len(W), BITS, replace=False)  # same cells as §7.7 S1
        sub = None if st is None else (st[0][cells], st[1][cells])

        def bits(X, s):
            A = activations(X, s, W[cells])
            return ((A - sub[0]) / sub[1] if sub else A) > 0
        out["dense96"] = three(seed, bits(Xraw, rowsum).astype(np.float64), bits(Xq, rq).astype(np.float64), sets)
    return out


def train_rows():
    X = np.load(DATA)["X"][N_DB:N_EXT].astype(np.float64)
    return X - X.mean(1, keepdims=True)


def kmeans_templates(Xtr, m, seed):
    """m MiniBatchKMeans centres, each sparsified to its FANIN largest |values| as +-1."""
    from sklearn.cluster import MiniBatchKMeans
    C = MiniBatchKMeans(n_clusters=m, n_init=1, batch_size=4096, max_iter=100,
                        random_state=int(np.random.default_rng([seed, 20]).integers(2**31))).fit(Xtr).cluster_centers_
    return sparsify(C)


def sparsify(C):
    """Each row keeps its FANIN largest |values| as their sign (+-1); the rest are 0."""
    W = np.zeros_like(C)
    top = np.argpartition(-np.abs(C), FANIN, axis=1)[:, :FANIN]
    np.put_along_axis(W, top, np.sign(np.take_along_axis(C, top, 1)), 1)
    return W


def itq(V, rng, iters=ITQ_ITERS):
    """ITQ (Gong & Lazebnik 2011): orthogonal R minimising ||sign(VR) - VR||_F. Returns R, errors."""
    R = np.linalg.qr(rng.standard_normal((V.shape[1],) * 2))[0]
    errs = []
    for _ in range(iters):
        Z = V @ R
        B = np.where(Z >= 0, 1.0, -1.0)
        errs.append(float(((B - Z) ** 2).sum()))
        U, _, Vt = np.linalg.svd(B.T @ V)  # Procrustes: R = argmax tr(B^T V R)
        R = (U @ Vt).T
    errs.append(float(((np.where(V @ R >= 0, 1.0, -1.0) - V @ R) ** 2).sum()))
    return R, errs


def itq_codes(Xtr, Xc, Xq_c, seed):
    mean = Xtr.mean(0)
    P = np.linalg.svd(Xtr - mean, full_matrices=False)[2][:BITS].T  # PCA to 96 dims
    R, errs = itq((Xtr - mean) @ P, np.random.default_rng([seed, 21]))
    check_itq(R, errs)
    code = lambda X: ((X - mean) @ P @ R >= 0).astype(np.float64)
    return code(Xc), code(Xq_c), errs


def check_itq(R, errs):
    assert np.abs(R.T @ R - np.eye(len(R))).max() < 1e-6, "ITQ rotation is not orthogonal"
    assert all(b <= a * (1 + 1e-12) for a, b in zip(errs, errs[1:])), "ITQ quantisation error went up"


def self_check():
    rng = np.random.default_rng(0)
    V = rng.standard_normal((500, 16)) @ rng.standard_normal((16, 16))
    R, errs = itq(V, np.random.default_rng(1))
    check_itq(R, errs)
    assert errs[-1] < errs[0], "ITQ did not reduce the quantisation error"
    A = rng.standard_normal((300, 5)) * [1, 10, 100, 1e3, 1e4] + 7
    mu, sd = cell_stats(A)
    Z = (A - mu) / sd
    assert np.abs(Z.mean(0)).max() < 1e-6 and np.abs(Z.std(0) - 1).max() < 1e-6, "normalisation is off"


def data_stage(Xraw, rowsum, Xc, Xext):
    Xtr = train_rows()
    out = {"A": {}, "A_norm": {}, "K": {}, "K_norm": {}, "ITQ96": {}}
    for seed in SEEDS:
        sets = setup(seed, Xc, Xext)
        Xq, rq, _ = sets[4]
        WA = np.load(RESULTS / "W" / f"A_s{seed}.npz")["W"].astype(np.float64)
        for g, norm in (("A", False), ("A_norm", True)):
            out[g][seed] = {m: sparse_and_dense(WA[:m], Xraw, rowsum, sets, seed, norm, dense=(m == M))
                            for m in (128, M)}
        rec = json.loads((RESULTS / f"A_s{seed}.json").read_text(encoding="utf-8"))
        assert out["A"][seed][M]["topk"]["map"] == next(c["map"] for c in rec["checkpoints"] if c["m"] == M)
        out["K"][seed], out["K_norm"][seed] = {}, {}
        for m in CHECKPOINTS:
            WK = kmeans_templates(Xtr, m, seed)
            out["K"][seed][m] = sparse_and_dense(WK, Xraw, rowsum, sets, seed, False, dense=False)
            out["K_norm"][seed][m] = sparse_and_dense(WK, Xraw, rowsum, sets, seed, True, dense=False)
            print(f"K s{seed} m={m} {100 * out['K'][seed][m]['topk']['map']:.1f} "
                  f"norm {100 * out['K_norm'][seed][m]['topk']['map']:.1f}", flush=True)
        H, Hq, errs = itq_codes(Xtr, Xc, Xq - Xq.mean(1, keepdims=True), seed)
        out["ITQ96"][seed] = {**three(seed, H, Hq, sets), "quant_err": [errs[0], errs[-1]]}
        print(f"s{seed}: A_norm {100 * out['A_norm'][seed][M]['topk']['map']:.1f}/"
              f"{100 * out['A_norm'][seed][M]['dense96']['map']:.1f}  ITQ96 {100 * out['ITQ96'][seed]['map']:.1f}",
              flush=True)
    return out


def grown_stage(Xraw, rowsum, Xc, Xext):
    out = {}
    for g in ("E", "E_norm", "C_norm", "D_norm", "D_FN_norm"):
        out[g] = {}
        for seed in SEEDS:
            sets = setup(seed, Xc, Xext)
            W = np.load(RESULTS / "W" / f"{g}_s{seed}.npz")["W"].astype(np.float64)[:M]
            r = out[g][seed] = sparse_and_dense(W, Xraw, rowsum, sets, seed, g.endswith("_norm"),
                                                dense=g in ("E", "E_norm"))
            rec = json.loads((RESULTS / f"{g}_s{seed}.json").read_text(encoding="utf-8"))
            assert r["topk"]["map"] == next(c["map"] for c in rec["checkpoints"] if c["m"] == M), \
                f"{g} s{seed}: top-k from saved W does not reproduce the growth run"
        print(g, "ok", flush=True)
    return out


def main():
    self_check()
    if "--check" in sys.argv:
        print("supplement3 self-check ok")
        return
    stage = sys.argv[1]
    Xraw, rowsum, Xc, Xext = load()
    out = (data_stage if stage == "data" else grown_stage)(Xraw, rowsum, Xc, Xext)
    with open(OUT / f"supplement3_{stage}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

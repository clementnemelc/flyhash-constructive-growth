"""Day-2/3 constructive growth of the Kenyon-cell layer (README §4).

Usage:  python grow.py --group {A,A8,B,C,D,E,D_FN,C_norm,D_norm,D_FN_norm,E_norm} --seed 0
        python grow.py --check          # the two self-checks of §4.4 only
Group A8 is group A with every cell sampled like R8 (probability proportional to
pixel variance). Group F is not grown: it is group E's network evaluated without
the top-k step, recorded at every checkpoint of an E run in three versions:
F (per point, k random cells with activation > 0), F_sign (one fixed random set
of k cells shared by all points, tag = sign of activation) and F_val (same cells,
activation values kept, closest to the paper's random-tag control).
Every checkpoint is also scored on 1,000 queries from outside the database
(MNIST rows 60,000-69,999, the official test set) under the key "ext".
Each run saves its projection matrix W (int8) to results/growth/W/.
Each run writes results/growth/<group>_s<seed>.json (one file per run, so runs can go
in parallel); report.py merges them into results/growth.json.

Activations are computed exactly: d * (x - mean(x)) @ w from the raw integer
pixels in float64, so every product and sum is an integer below 2**53 and the
incremental top-k equals the from-scratch top-k bit for bit. Ties between equal
activations go to the lower cell index (§4.4).

Groups <G>_norm (README §7.8) grow like <G> but rank cells by their normalised
activation (a - mu_c) / max(sigma_c, 1e-8), with mu_c and sigma_c taken over the
10,000 database points; outside-database queries reuse the database statistics.
The statistics of a cell are computed once, the same way for a new candidate and
for a whole matrix (cell_stats), so incremental top-k still equals from-scratch.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import scipy.sparse as sp

from evaluate import hash_ranking, mean_average_precision, precision_at_R, true_neighbors
from run_baseline import DATA, HERE, N_DB, P

K = 8
FANIN = 78  # = P * 784, shared by all three sources
M0, M_A = 4 * K, 7840
CHECKPOINTS = (64, 128, 256, 512, 1024, 2048, 3920)
N_GROW_Q, N_EVAL_Q, N_SCORE_Q = 1000, 1000, 200
N_EXT = 60_000  # MNIST rows from here on are the official test set
GROUPS = {"B": ("R0",), "C": ("R0", "R8"), "D": ("R0", "R11"), "E": ("R0", "R8", "R11"),
          "D_FN": ("R0", "R11_FN")}  # D_FN: §7.7 S3, R11 without inhibitory synapses
GROUPS.update({f"{g}_norm": GROUPS[g] for g in ("C", "D", "D_FN", "E")})  # §7.8 N
RESULTS = HERE / "results" / "growth"


def load():
    """Raw database pixels (float64, integer-valued), their row sums, the mean-centred
    database, and the raw MNIST test rows used as outside-database queries."""
    X = np.load(DATA)["X"]
    Xraw, Xext = X[:N_DB].astype(np.float64), X[N_EXT:].astype(np.float64)
    return Xraw, Xraw.sum(1), Xraw - Xraw.mean(1, keepdims=True), Xext


def activations(Xraw, rowsum, W):
    """d * (X - mean) @ W.T, exact."""
    return Xraw.shape[1] * (Xraw @ W.T) - rowsum[:, None] * W.sum(1)[None, :]


def cell_stats(A):
    """Per-cell (column) mean and max(std, 1e-8) of activations A (points x cells).
    Rows of a contiguous transpose, so one column gives the same bits alone or in a matrix."""
    At = np.ascontiguousarray(A.T)
    return At.mean(1), np.maximum(At.std(1), 1e-8)


def topk_scratch(Xraw, rowsum, W, chunk=1000, stats=None):
    """Top-K cells per point, sorted by (-activation, cell index); stats = (mu, sd) normalises."""
    idx, val = np.empty((len(Xraw), K), np.int64), np.empty((len(Xraw), K))
    for s in range(0, len(Xraw), chunk):
        A = activations(Xraw[s:s + chunk], rowsum[s:s + chunk], W)
        if stats is not None:
            A = (A - stats[0]) / stats[1]
        o = np.argsort(-A, axis=1, kind="stable")[:, :K]
        idx[s:s + chunk], val[s:s + chunk] = o, np.take_along_axis(A, o, 1)
    return idx, val


def insert_cell(idx, val, a, j):
    """Top-K after adding cell j (larger than every existing index) with activations a."""
    r = np.flatnonzero(a > val[:, -1])  # strict: on a tie the older cell keeps its place
    if len(r) == 0:
        return idx, val
    idx, val = idx.copy(), val.copy()
    v = np.concatenate([val[r, :-1], a[r, None]], 1)
    i = np.concatenate([idx[r, :-1], np.full((len(r), 1), j)], 1)
    o = np.argsort(-v, axis=1, kind="stable")
    val[r], idx[r] = np.take_along_axis(v, o, 1), np.take_along_axis(i, o, 1)
    return idx, val


def tags(rows, cols, n):
    """Binary tag matrix (n x M_A) with a one at each (row, cell)."""
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, M_A))


def topk_tags(idx):
    return tags(np.repeat(np.arange(len(idx)), K), idx.ravel(), len(idx))


def random_positive_tags(Xraw, rowsum, W, rng, chunk=1000):
    """Group F: per point, K random cells among those with activation > 0 (fewer if not enough)."""
    rows, cols = [], []
    for s in range(0, len(Xraw), chunk):
        A = activations(Xraw[s:s + chunk], rowsum[s:s + chunk], W)
        keys = np.where(A > 0, rng.random(A.shape), -1.0)
        o = np.argsort(-keys, axis=1)[:, :K]
        r, c = np.nonzero(np.take_along_axis(keys, o, 1) >= 0)
        rows.append(r + s)
        cols.append(o[r, c])
    return tags(np.concatenate(rows), np.concatenate(cols), len(Xraw))


def propose(source, n, rng, ctx):
    """n candidate weight vectors in {-1, 0, +1}^d from one source (§4.3).

    R11_FN (§7.7 S3) draws error pairs exactly like R11 but builds every cell the
    false-negative way (+1 on the pixels high in both), so it has no -1 weights.
    """
    d = ctx["Xraw"].shape[1]
    if source == "R0":
        return [(rng.random(d) < P).astype(np.float64) for _ in range(n)]
    if source == "R8":
        return [(rng.random(d) < ctx["p8"]).astype(np.float64) for _ in range(n)]
    out, X = [], ctx["Xraw"]
    for t in range(n):
        kind = "fn" if t % 2 == 0 else "fp"  # half false negatives, half false positives
        pairs = ctx[kind] if len(ctx[kind]) else ctx["fp" if kind == "fn" else "fn"]
        if not len(pairs):
            break  # shortcut: no errors left, the pool just shrinks; never seen on MNIST
        q, j = pairs[rng.integers(len(pairs))]
        w = np.zeros(d)
        if kind == "fn" or source == "R11_FN":  # excite on pixels high in both
            w[np.argpartition(-np.minimum(X[q], X[j]), FANIN)[:FANIN]] = 1
        else:  # false neighbour hashed together: fire for q, stay silent for j
            diff = X[q] - X[j]
            w[np.argpartition(-diff, FANIN // 2)[:FANIN // 2]] = 1
            w[np.argpartition(diff, FANIN // 2)[:FANIN // 2]] = -1
        out.append(w)
    return out


def error_pairs(pred, truth, queries):
    """(query, point) pairs that are false negatives and false positives of the current hash."""
    fn = [(q, j) for q, p, t in zip(queries, pred, truth) for j in np.setdiff1d(t, p)]
    fp = [(q, j) for q, p, t in zip(queries, pred, truth) for j in np.setdiff1d(p, t)]
    return np.array(fn, dtype=np.int64).reshape(-1, 2), np.array(fp, dtype=np.int64).reshape(-1, 2)


def split_pool(total, sources, rng):
    """Split a fixed candidate total evenly over the sources; the remainder goes to random ones."""
    n = np.full(len(sources), total // len(sources))
    n[rng.choice(len(sources), total % len(sources), replace=False)] += 1
    return dict(zip(sources, n))


def r0_stream(seed):
    """R0 cells and group A share this stream, so 'accept every R0 proposal' rebuilds group A."""
    return np.random.default_rng([seed, 0])


def score(pred, truth):
    return {"map": mean_average_precision(pred, truth, "hits"), "p200": precision_at_R(pred, truth)}


def checkpoint(m, W, idx, Xraw, rowsum, eq, e_truth, ext, seed, sources=None, f_rngs=None, stats=None):
    R, H = e_truth.shape[1], topk_tags(idx)
    exc, inh = int((W > 0).sum()), int((W < 0).sum())
    rec = {"m": m, "exc": exc, "inh": inh, "cost": exc + inh + m, **score(hash_ranking(H, eq, R, seed), e_truth)}
    Xq, rq, q_truth = ext
    rec["ext"] = score(hash_ranking(H, None, R, seed, Hq=topk_tags(topk_scratch(Xq, rq, W, stats=stats)[0])), q_truth)
    if sources is not None:
        rec["sources"] = {s: sources.count(s) for s in ("init", "R0", "R8", "R11", "R11_FN")}
    if f_rngs is not None:
        f_rand, f_fixed = f_rngs
        rec["F"] = score(hash_ranking(random_positive_tags(Xraw, rowsum, W, f_rand), eq, R, seed), e_truth)
        A = activations(Xraw, rowsum, W[f_fixed.choice(m, K, replace=False)])
        rec["F_sign"] = score(hash_ranking(sp.csr_matrix(np.sign(A)), eq, R, seed), e_truth)
        rec["F_val"] = score(hash_ranking(sp.csr_matrix(A), eq, R, seed), e_truth)
    return rec


def setup(seed, Xc, Xext):
    split = np.random.default_rng([seed, 1]).permutation(N_DB)
    gq, eq = split[:N_GROW_Q], split[N_GROW_Q:N_GROW_Q + N_EVAL_Q]
    Xq = Xext[np.random.default_rng([seed, 5]).choice(len(Xext), N_EVAL_Q, replace=False)]
    ext = (Xq, Xq.sum(1), true_neighbors(Xc, Xq - Xq.mean(1, keepdims=True)))
    return gq, true_neighbors(Xc, gq), eq, true_neighbors(Xc, eq), ext


def r8_probs(Xraw):
    """R8 sampling probability per pixel: proportional to its variance on the raw database."""
    v = Xraw.var(0)
    return np.minimum(1.0, FANIN * v / v.sum())


def save_w(group, seed, W):
    (RESULTS / "W").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "W" / f"{group}_s{seed}.npz", W=W.astype(np.int8))


def run_a(group, seed, Xraw, rowsum, Xc, Xext, log=print):
    """Group A (R0 cells) or A8 (R8 cells): 7,840 cells at once; checkpoint m uses the first m."""
    _, _, eq, e_truth, ext = setup(seed, Xc, Xext)
    shape = (M_A, Xraw.shape[1])
    W = (r0_stream(seed).random(shape) < P if group == "A"
         else np.random.default_rng([seed, 6]).random(shape) < r8_probs(Xraw)).astype(np.float64)
    out = []
    for m in CHECKPOINTS + (M_A,):
        idx, _ = topk_scratch(Xraw, rowsum, W[:m])
        out.append(checkpoint(m, W[:m], idx, Xraw, rowsum, eq, e_truth, ext, seed))
        log(f"{group} s{seed} m={m} mAP {out[-1]['map']:.3f} p200 {out[-1]['p200']:.3f} ext {out[-1]['ext']['map']:.3f}")
    save_w(group, seed, W)
    return {"checkpoints": out}


def run_growth(group, seed, Xraw, rowsum, Xc, Xext, log=print, W0=None, pool_sources=None,
               checkpoints=CHECKPOINTS):
    """W0 (§7.9): start from these cells instead of M0 R0 cells. Then activations are always
    normalised, a step accepts only candidates with dmap > 0 (at most b), and 3 steps in a row
    with nothing accepted stop growth at m_stop (later checkpoints are left out)."""
    gq, g_truth, eq, e_truth, ext = setup(seed, Xc, Xext)
    R, d = g_truth.shape[1], Xraw.shape[1]
    rng_r0, rng = r0_stream(seed), np.random.default_rng([seed, 2])
    f_rngs = (np.random.default_rng([seed, 3]), np.random.default_rng([seed, 4])) if group == "E" else None
    h = W0 is not None
    norm = group.endswith("_norm") or h
    pool_sources = pool_sources or GROUPS[group]
    ctx = {"Xraw": Xraw, "p8": r8_probs(Xraw)}
    if h:
        W, sources = W0.astype(np.float64), ["init"] * len(W0)
    else:
        W, sources = (rng_r0.random((M0, d)) < P).astype(np.float64), ["R0"] * M0
    mu, sd = cell_stats(activations(Xraw, rowsum, W))
    idx, val = topk_scratch(Xraw, rowsum, W, stats=(mu, sd) if norm else None)
    m, steps, ckpts, empty, m_stop = len(W), [], [], 0, None
    for cp in checkpoints:
        while m < cp and m_stop is None:
            b = min(math.ceil(m / 16), cp - m)
            pool = split_pool(2 * b, pool_sources, rng)
            sel = rng.choice(N_GROW_Q, N_SCORE_Q, replace=False)  # shared by every candidate this step
            q, tr, tie = gq[sel], g_truth[sel], int(rng.integers(2**31))
            base_pred = hash_ranking(topk_tags(idx), q, R, tie)
            base = mean_average_precision(base_pred, tr, "hits")
            if pool.get("R11") or pool.get("R11_FN"):
                ctx["fn"], ctx["fp"] = error_pairs(base_pred, tr, q)
            cands = [(w, s) for s, n in pool.items()
                     for w in propose(s, int(n), rng_r0 if s == "R0" else rng, ctx)]
            acts, gains = [], []
            for w, _ in cands:
                a = activations(Xraw, rowsum, w[None])
                st = cell_stats(a)
                a = ((a - st[0]) / st[1] if norm else a)[:, 0]
                i2, _ = insert_cell(idx, val, a, m)
                acts.append((a, st))
                gains.append(mean_average_precision(hash_ranking(topk_tags(i2), q, R, tie), tr, "hits") - base)
            take = np.argsort(-np.array(gains), kind="stable")[:b]  # greedy batch, no interactions
            if h:
                take = [c for c in take if gains[c] > 0]
                empty = 0 if take else empty + 1
                if empty == 3:
                    m_stop = m
            for c in take:
                w, s = cands[c]
                idx, val = insert_cell(idx, val, acts[c][0], m)
                W = np.vstack([W, w])
                mu, sd = np.append(mu, acts[c][1][0]), np.append(sd, acts[c][1][1])
                sources.append(s)
                steps.append({"m": m + 1, "source": s, "dmap": float(gains[c]),
                              "exc": int((w > 0).sum()), "inh": int((w < 0).sum())})
                m += 1
        if m_stop is not None:
            break
        ckpts.append(checkpoint(m, W, idx, Xraw, rowsum, eq, e_truth, ext, seed, sources, f_rngs,
                                (mu, sd) if norm else None))
        log(f"{group} s{seed} m={m} mAP {ckpts[-1]['map']:.3f} p200 {ckpts[-1]['p200']:.3f} "
            f"syn {ckpts[-1]['exc'] + ckpts[-1]['inh']} {ckpts[-1]['sources']}")
    assert "D_FN" not in group or (W >= 0).all(), "D_FN grew an inhibitory synapse"
    assert not h or all(st["dmap"] > 0 for st in steps), "§7.9: accepted a candidate with dmap <= 0"
    save_w(group, seed, W)
    out = {"checkpoints": ckpts, "steps": steps, "m_stop": m_stop}
    if m_stop is not None:
        out["at_stop"] = checkpoint(m, W, idx, Xraw, rowsum, eq, e_truth, ext, seed, sources, None, (mu, sd))
        log(f"{group} s{seed} stopped at m={m}: mAP {out['at_stop']['map']:.3f}")
    return out


def self_check(Xraw, rowsum, n=2000, m=256):
    """§4.4: (1) incremental top-k == from scratch, ties included, raw and normalised;
    (2) one R0 proposal per step, always accepted, rebuilds group A's first m cells;
    (3) §7.8: normalised activations have mean ~0 and std ~1 per cell on the database."""
    X, s = Xraw[:n], rowsum[:n]
    W = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], p=[0.05, 0.9, 0.05], size=(60, Xraw.shape[1]))
    W[30:] = W[:30]  # twins tie exactly on every point; the older twin must always win
    idx, val = topk_scratch(X, s, W[:K])
    for j in range(K, len(W)):  # compare after every insert: later cells can hide a wrong tie
        idx, val = insert_cell(idx, val, activations(X, s, W[j:j + 1])[:, 0], j)
        assert np.array_equal(idx, topk_scratch(X, s, W[:j + 1])[0]), f"incremental != scratch at cell {j}"
    st = cell_stats(activations(X, s, W[:K]))
    idx, val = topk_scratch(X, s, W[:K], stats=st)
    for j in range(K, len(W)):
        a = activations(X, s, W[j:j + 1])
        sj = cell_stats(a)
        st = (np.append(st[0], sj[0]), np.append(st[1], sj[1]))
        idx, val = insert_cell(idx, val, ((a - sj[0]) / sj[1])[:, 0], j)
        assert np.array_equal(idx, topk_scratch(X, s, W[:j + 1], stats=st)[0]), f"normalised incremental != scratch at {j}"
    Wp = W[np.abs(W).sum(1) > 0]
    A = activations(X, s, Wp)
    mu, sd = cell_stats(A)
    Z = (A - mu) / sd
    assert np.abs(Z.mean(0)).max() < 1e-6 and np.abs(Z.std(0) - 1).max() < 1e-6, "normalisation is off"
    rng = r0_stream(7)
    G = (rng.random((M0, Xraw.shape[1])) < P).astype(np.float64)
    idx, val = topk_scratch(X, s, G)
    for j in range(M0, m):
        w = propose("R0", 1, rng, {"Xraw": X})[0]
        G = np.vstack([G, w])
        idx, val = insert_cell(idx, val, activations(X, s, w[None])[:, 0], j)
    A = (r0_stream(7).random((M_A, Xraw.shape[1])) < P).astype(np.float64)[:m]
    assert np.array_equal(G, A), "R0 stream does not rebuild group A's cells"
    assert np.array_equal(idx, topk_scratch(X, s, A)[0]), "accept-all growth != group A top-k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["A", "A8", *GROUPS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    Xraw, rowsum, Xc, Xext = load()
    self_check(Xraw, rowsum)
    print("self-check ok", flush=True)
    if a.check or not a.group:
        return
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)
    res = (run_a(a.group, a.seed, Xraw, rowsum, Xc, Xext, log) if a.group in ("A", "A8")
           else run_growth(a.group, a.seed, Xraw, rowsum, Xc, Xext, log))
    res["seconds"] = time.time() - t0
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{a.group}_s{a.seed}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

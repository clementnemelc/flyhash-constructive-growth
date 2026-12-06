"""Second supplement round, README §7.7: S2 (activation scale of R0 vs R8 cells) and
S1 (removing the top-k step on the same cells, at equal and full code length).

Usage:  python supplement.py
Needs the saved W of groups A and E (results/growth/W/). Writes results/supplement.json.
"""
from __future__ import annotations

import json

import numpy as np

from evaluate import hash_ranking
from grow import (M_A, P, RESULTS, activations, load, r8_probs, score, setup, topk_scratch,
                  topk_tags)

SEEDS = range(10)
M = 3920
N_S2 = 1000  # cells of each kind in S2
DENSE_BITS = 96  # = K * ceil(log2 3920): the length of an 8-index top-k code


def s2(seed, Xraw, rowsum):
    """R0 vs R8 cells, N_S2 each: activation scale, share of the top-K slots, edge synapses."""
    d = Xraw.shape[1]
    W0 = (np.random.default_rng([seed, 10]).random((N_S2, d)) < P).astype(np.float64)
    W8 = (np.random.default_rng([seed, 11]).random((N_S2, d)) < r8_probs(Xraw)).astype(np.float64)
    W = np.vstack([W0, W8])  # R8 cells get the higher indices, so they lose exact ties
    A = activations(Xraw, rowsum, W) / d  # back to (x - mean(x)) @ w units
    idx, _ = topk_scratch(Xraw, rowsum, W)
    edge = Xraw.var(0) == 0
    return {
        "act_mean": {"R0": float(A[:, :N_S2].mean()), "R8": float(A[:, N_S2:].mean())},
        "act_std": {"R0": float(A[:, :N_S2].std()), "R8": float(A[:, N_S2:].std())},
        "r8_share_topk": float((idx >= N_S2).mean()),
        "fanin": {"R0": float(W0.sum(1).mean()), "R8": float(W8.sum(1).mean())},
        "edge_synapses": {"R0": float(W0[:, edge].sum(1).mean()), "R8": float(W8[:, edge].sum(1).mean())},
        "n_edge_pixels": int(edge.sum()),
    }


def s1(group, seed, Xraw, rowsum, Xc, Xext):
    """Top-K tags vs dense sign codes on the same M cells, database and outside queries."""
    W = np.load(RESULTS / "W" / f"{group}_s{seed}.npz")["W"].astype(np.float64)[:M]
    _, _, eq, e_truth, (Xq, rq, q_truth) = setup(seed, Xc, Xext)
    R = e_truth.shape[1]

    def both(H, Hq):
        return {**score(hash_ranking(H, eq, R, seed), e_truth),
                "ext": score(hash_ranking(H, None, R, seed, Hq=Hq), q_truth)}

    def dense(cells):
        bits = lambda X, s: (activations(X, s, W[cells]) > 0).astype(np.float64)
        return both(bits(Xraw, rowsum), bits(Xq, rq))

    cells96 = np.random.default_rng([seed, 7]).choice(M, DENSE_BITS, replace=False)
    return {
        "topk": both(topk_tags(topk_scratch(Xraw, rowsum, W)[0]), topk_tags(topk_scratch(Xq, rq, W)[0])),
        "dense96": dense(cells96),
        "dense3920": dense(np.arange(M)),
    }


def main():
    Xraw, rowsum, Xc, Xext = load()
    assert M <= M_A
    out = {"S2": {}, "S1": {"E": {}, "A": {}}}
    for seed in SEEDS:
        out["S2"][seed] = s2(seed, Xraw, rowsum)
        print(f"S2 s{seed}: R8 share {out['S2'][seed]['r8_share_topk']:.3f}", flush=True)
    for seed in SEEDS:
        for g in ("E", "A"):
            r = out["S1"][g][seed] = s1(g, seed, Xraw, rowsum, Xc, Xext)
            run = json.loads((RESULTS / f"{g}_s{seed}.json").read_text(encoding="utf-8"))
            recorded = next(c["map"] for c in run["checkpoints"] if c["m"] == M)
            assert r["topk"]["map"] == recorded, f"{g} s{seed}: top-k from saved W does not reproduce the growth run"
            print(f"S1 {g} s{seed}: " + "  ".join(f"{v} {100 * r[v]['map']:.1f}/{100 * r[v]['ext']['map']:.1f}"
                                                  for v in r), flush=True)
    with open(RESULTS.parent / "supplement.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

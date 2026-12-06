"""Evaluation protocol of Dasgupta et al. 2017 (README §2).

- True neighbours: the 2% nearest database points (Euclidean, input space).
- Predicted neighbours: the 2% nearest in hash space, ties broken at random.
- mAP: AP = (1/R) * sum_{i<=R} P@i * 1[rank i is a true neighbour], R = 2% of n.
The query itself is in the database; it is excluded from both rankings.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def sq_dists(Q, D) -> np.ndarray:
    """Squared Euclidean distances (|Q| x |D|); Q, D dense arrays or sparse matrices."""
    if sp.issparse(Q):
        qn = np.asarray(Q.multiply(Q).sum(1)).ravel()
        dn = np.asarray(D.multiply(D).sum(1)).ravel()
        cross = (Q @ D.T).toarray()
    else:
        Q, D = np.asarray(Q, np.float64), np.asarray(D, np.float64)
        qn, dn, cross = (Q * Q).sum(1), (D * D).sum(1), Q @ D.T
    return qn[:, None] + dn[None, :] - 2.0 * cross


def _query_dists(D, queries) -> np.ndarray:
    """Distances from queries to the database D; database-row queries skip themselves."""
    queries = np.asarray(queries)
    if queries.ndim == 2:
        return sq_dists(queries, D)
    dist = sq_dists(D[queries], D)
    dist[np.arange(len(queries)), queries] = np.inf
    return dist


def true_neighbors(X: np.ndarray, queries, frac: float = 0.02) -> np.ndarray:
    """Indices of the frac*n nearest database points to each query (unordered).

    queries: database row indices (the query itself is excluded), or a 2-D array
    of query vectors from outside the database.
    """
    R = int(round(frac * len(X)))
    dist = _query_dists(X, queries)
    return np.argpartition(dist, R - 1, axis=1)[:, :R]


def hash_ranking(H, queries, R: int, seed: int, Hq=None) -> np.ndarray:
    """Top-R database indices per query in hash space, ties broken at random.

    Hq: hashes of queries from outside the database (then `queries` is ignored).
    """
    dist = sq_dists(Hq, H) if Hq is not None else _query_dists(H, queries)
    tiebreak = np.random.default_rng(seed).random(dist.shape)
    thr = np.partition(dist, R - 1, axis=1)[:, R - 1]
    out = np.empty((len(dist), R), dtype=np.int64)
    for i, (d, tb, t) in enumerate(zip(dist, tiebreak, thr)):
        cand = np.flatnonzero(d <= t)  # everything that can reach the top R, incl. all ties
        out[i] = cand[np.lexsort((tb[cand], d[cand]))][:R]
    return out


def mean_average_precision(pred: np.ndarray, truth: np.ndarray, norm: str = "R") -> float:
    """mAP of ranked predictions (q x R) against true-neighbour sets (q x R).

    norm="R": AP divided by R, TREC style (README §2 point 2, first pass).
    norm="hits": AP averaged over the hits only, i.e. divided by the number of true
    neighbours retrieved (the hashing-code variant; the §3.4 debug round, used from
    day 2 on). A query with no hits scores 0. One hit at rank 1 already gives AP = 1,
    so report precision_at_R alongside it.
    """
    rel = _relevance(pred, truth)
    R = truth.shape[1]
    prec_at_i = np.cumsum(rel, axis=1) / np.arange(1, R + 1)
    denom = R if norm == "R" else np.maximum(rel.sum(1), 1)
    return float(((prec_at_i * rel).sum(1) / denom).mean())


def precision_at_R(pred: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of the top-R predictions that are true neighbours, averaged over queries."""
    return float(_relevance(pred, truth).mean())


def _relevance(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.array([np.isin(p, t) for p, t in zip(pred, truth)], dtype=np.float64)


def self_check() -> None:
    """Perfect hash -> mAP 1; random or all-tied hash -> near-chance mAP (well under 1%)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 20))
    q = rng.choice(2000, 200, replace=False)
    truth = true_neighbors(X, q)
    R = truth.shape[1]
    assert mean_average_precision(hash_ranking(X, q, R, 0), truth) > 0.999
    rand = mean_average_precision(hash_ranking(rng.standard_normal((2000, 20)), q, R, 0), truth)
    assert rand < 0.01, rand
    tied = mean_average_precision(hash_ranking(np.zeros((2000, 1)), q, R, 0), truth)
    assert tied < 0.01, tied  # all-tied hash must score chance, not index order
    ext = true_neighbors(X, X[q])  # outside-database path: the copy of itself is not skipped
    assert all(qi in row for qi, row in zip(q, ext))


if __name__ == "__main__":
    self_check()
    print("evaluate self-check ok")

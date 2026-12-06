"""FlyHash (Dasgupta et al. 2017) and the dense-Gaussian LSH it is compared with.

Hashes are returned as scipy.sparse CSR (n x m) so that hash-space distances
stay cheap even for m = 7,840 Kenyon cells with only k non-zeros per row.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def fly_activations(X: np.ndarray, m: int, p: float, seed: int) -> np.ndarray:
    """Kenyon-cell activations X @ M.T with a sparse binary projection M (m x d).

    Each Kenyon cell samples each input independently with probability p.
    """
    rng = np.random.default_rng(seed)
    M = (rng.random((m, X.shape[1])) < p).astype(np.float32)
    return X.astype(np.float32) @ M.T


def top_k_tags(A: np.ndarray, k: int, binary: bool = True) -> sp.csr_matrix:
    """Winner-take-all: keep the k largest activations per row (APL inhibition)."""
    n = A.shape[0]
    idx = np.argpartition(-A, k - 1, axis=1)[:, :k]
    vals = np.ones((n, k)) if binary else np.take_along_axis(A, idx, axis=1).astype(np.float64)
    rows = np.repeat(np.arange(n), k)
    return sp.csr_matrix((vals.ravel(), (rows, idx.ravel())), shape=A.shape)


def fly_hash(X: np.ndarray, m: int, p: float, k: int, seed: int, binary: bool = True) -> sp.csr_matrix:
    """FlyHash tag of length k from m Kenyon cells (sampling rate p)."""
    return top_k_tags(fly_activations(X, m, p, seed), k, binary)


def lsh_hash(X: np.ndarray, k: int, seed: int, binary: bool = True) -> sp.csr_matrix:
    """Classic LSH: dense i.i.d. Gaussian projection to k dims; sgn(Mx) if binary."""
    rng = np.random.default_rng(seed)
    H = X.astype(np.float64) @ rng.standard_normal((X.shape[1], k))
    return sp.csr_matrix(np.sign(H) if binary else H)

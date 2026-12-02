"""Vector quantizers used in FastText.zip (Sec. 3.2, Table 5): PQ, OPQ, LSH.

Each returns the reconstruction of the matrix (what the classifier sees at test time)
plus the bytes needed to store it. b = 8 bits per code throughout (256 centroids).

`norm=True` is the paper's "norm" variant: the magnitude is stored separately with one
extra byte (a 256-level scalar quantizer) and only the direction is vector-quantized.
"""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

KSUB = 256  # 2^b, b = 8


@dataclass
class Quantized:
    Ahat: np.ndarray
    code_bytes: int        # per-row codes (k bytes, +1 if norm)
    codebook_bytes: int    # centroids, norm levels, rotation


def _clustering(niter: int, max_points: int | None, seed: int) -> faiss.ClusteringParameters:
    cp = faiss.ClusteringParameters()
    cp.niter = niter
    cp.seed = seed
    cp.max_points_per_centroid = max_points if max_points else 1 << 30
    cp.verbose = False
    return cp


def scalar_quantize(v: np.ndarray, mode: str, niter=25, max_points=None, seed=1234):
    """256-level 1-D quantizer for the norms.

    mode="kmeans": 1-D k-means on raw norms (what current upstream fastText does).
    mode="logkmeans": 1-D k-means on log-norms (relative error, scale invariant).
    mode="loguniform": 256 levels evenly spaced in log space between min and max.
    """
    v = v.astype(np.float32)
    if mode == "loguniform":
        lv = np.log(np.maximum(v, 1e-12))
        lo, hi = float(lv.min()), float(lv.max())
        levels = np.linspace(lo, hi, KSUB, dtype=np.float32)
        codes = np.clip(np.rint((lv - lo) / max(hi - lo, 1e-12) * (KSUB - 1)), 0, KSUB - 1).astype(int)
        return np.exp(levels[codes]).astype(np.float32)
    x = np.log(np.maximum(v, 1e-12)) if mode == "logkmeans" else v
    x = np.ascontiguousarray(x.reshape(-1, 1))
    km = faiss.Clustering(1, KSUB, _clustering(niter, max_points, seed))
    index = faiss.IndexFlatL2(1)
    km.train(x, index)
    _, I = index.search(x, 1)
    c = faiss.vector_to_array(km.centroids).reshape(-1)
    r = c[I.ravel()]
    return (np.exp(r) if mode == "logkmeans" else r).astype(np.float32)


def _pq(X: np.ndarray, k: int, niter: int, max_points, seed) -> np.ndarray:
    d = X.shape[1]
    pq = faiss.ProductQuantizer(d, k, 8)
    pq.cp = _clustering(niter, max_points, seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    pq.train(X)
    return pq.decode(pq.compute_codes(X))


def _opq(X: np.ndarray, k: int, niter: int, max_points, seed) -> np.ndarray:
    d = X.shape[1]
    X = np.ascontiguousarray(X, dtype=np.float32)
    opq = faiss.OPQMatrix(d, k)
    opq.niter = 50
    opq.niter_pq = 4
    opq.max_train_points = X.shape[0] if not max_points else min(X.shape[0], max_points * KSUB)
    opq.verbose = False
    opq.train(X)
    Xr = opq.apply(X)
    Xr_hat = _pq(Xr, k, niter, max_points, seed)
    return opq.reverse_transform(Xr_hat)


def _lsh_directions(X: np.ndarray, nbits: int, seed: int) -> np.ndarray:
    """Charikar sign-random-projection with a random orthogonal frame (Jegou et al. 2008).

    Returns unit-norm reconstructed directions: normalize(Q^T sign(Q x))."""
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((max(nbits, d), d))
    Q, _ = np.linalg.qr(G)           # (nbits, d), orthonormal columns
    Q = Q[:nbits].astype(np.float32)
    S = np.sign(X @ Q.T)
    S[S == 0] = 1
    R = S @ Q
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return R


def quantize(A: np.ndarray, method: str, k: int, norm: bool, norm_mode="kmeans",
             niter=25, max_points=None, seed=1234) -> Quantized:
    """Quantize every row of A with k bytes (+1 byte for the norm if norm=True)."""
    A = np.ascontiguousarray(A, dtype=np.float32)
    n, d = A.shape
    nrm = np.linalg.norm(A, axis=1)
    book = 0
    if method == "lsh":
        U = _lsh_directions(A, 8 * k, seed)
        book += 0  # the projection is regenerated from the seed
        if norm:
            Ahat = U * scalar_quantize(nrm, norm_mode, niter, max_points, seed)[:, None]
            book += KSUB * 4
        else:
            # No magnitude information: a single global scale (least squares).
            s = float(np.sum(A * U) / n)
            Ahat = U * s
        return Quantized(Ahat.astype(np.float32), n * (k + int(norm)), book)

    if norm:
        D = A / np.maximum(nrm, 1e-12)[:, None]
    else:
        D = A
    if method == "pq":
        Dhat = _pq(D, k, niter, max_points, seed)
    elif method == "opq":
        Dhat = _opq(D, k, niter, max_points, seed)
        book += d * d * 4
    else:
        raise ValueError(method)
    book += KSUB * d * 4  # k codebooks of 256 centroids of dimension d/k
    if norm:
        Ahat = Dhat * scalar_quantize(nrm, norm_mode, niter, max_points, seed)[:, None]
        book += KSUB * 4
    else:
        Ahat = Dhat
    return Quantized(np.ascontiguousarray(Ahat, dtype=np.float32), n * (k + int(norm)), book)

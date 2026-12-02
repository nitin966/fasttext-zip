"""Bottom-up retraining (Sec. 3.2): with the quantized input matrix frozen, retrain the
output matrix B with fastText's own SGD (softmax loss, per-example updates, learning
rate decaying linearly with the number of processed tokens). Single-threaded, so it
is deterministic.
"""
from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, fastmath=False)
def _sgd(H, y, ntok, valid, B, lr0, epochs, lr_update_rate):
    N, d = H.shape
    L = B.shape[0]
    total = epochs * np.sum(ntok)
    count = 0
    local = 0
    out = np.empty(L, dtype=np.float32)
    lr = lr0
    for _ in range(epochs):
        for i in range(N):
            if count >= total:
                return
            progress = count / total
            lr = lr0 * (1.0 - progress)
            local += ntok[i]
            if local > lr_update_rate:  # fastText syncs the global counter every 100 tokens
                count += local
                local = 0
            if not valid[i]:
                continue
            h = H[i]
            mx = -1e30
            for j in range(L):
                s = 0.0
                for t in range(d):
                    s += B[j, t] * h[t]
                out[j] = s
                if s > mx:
                    mx = s
            z = 0.0
            for j in range(L):
                out[j] = np.exp(out[j] - mx)
                z += out[j]
            for j in range(L):
                alpha = lr * ((1.0 if j == y[i] else 0.0) - out[j] / z)
                for t in range(d):
                    B[j, t] += alpha * h[t]


def retrain_output(H: np.ndarray, y: np.ndarray, ntok: np.ndarray, lengths: np.ndarray,
                   B: np.ndarray, lr: float = 0.1, epochs: int = 1) -> np.ndarray:
    """Return a retrained copy of B (warm-started from B, as in fastText quantize)."""
    B = np.array(B, dtype=np.float32, copy=True)
    valid = (y >= 0) & (lengths > 0)
    _sgd(np.ascontiguousarray(H, dtype=np.float32), y.astype(np.int32),
         ntok.astype(np.int64), valid, B, np.float32(lr), int(epochs), 100)
    return B


@numba.njit(cache=True, fastmath=False)
def _sgd_full(indptr, indices, counts, y, ntok, A, B, lr0, epochs, lr_update_rate):
    """fastText supervised SGD updating both A (input) and B (output), softmax loss."""
    N = indptr.size - 1
    d = A.shape[1]
    L = B.shape[0]
    total = epochs * np.sum(ntok)
    count = 0
    local = 0
    h = np.empty(d, dtype=np.float32)
    g = np.empty(d, dtype=np.float32)
    out = np.empty(L, dtype=np.float32)
    for _ in range(epochs):
        for i in range(N):
            if count >= total:
                return
            lr = lr0 * (1.0 - count / total)
            local += ntok[i]
            if local > lr_update_rate:
                count += local
                local = 0
            a, b = indptr[i], indptr[i + 1]
            if y[i] < 0 or a == b:
                continue
            n = 0.0
            for t in range(d):
                h[t] = 0.0
                g[t] = 0.0
            for p in range(a, b):
                c = counts[p]
                n += c
                for t in range(d):
                    h[t] += c * A[indices[p], t]
            for t in range(d):
                h[t] /= n
            mx = -1e30
            for j in range(L):
                s = 0.0
                for t in range(d):
                    s += B[j, t] * h[t]
                out[j] = s
                if s > mx:
                    mx = s
            z = 0.0
            for j in range(L):
                out[j] = np.exp(out[j] - mx)
                z += out[j]
            for j in range(L):
                alpha = lr * ((1.0 if j == y[i] else 0.0) - out[j] / z)
                for t in range(d):
                    g[t] += alpha * B[j, t]
                    B[j, t] += alpha * h[t]
            for p in range(a, b):
                c = counts[p] / n
                for t in range(d):
                    A[indices[p], t] += c * g[t]


def retrain_full(X, y, ntok, A, B, lr: float = 0.1, epochs: int = 1):
    """Fine-tune input rows and output matrix (upstream `quantize -retrain`). X is a CSR
    matrix (docs x rows of A) of feature counts. Returns retrained copies (A, B)."""
    A = np.array(A, dtype=np.float32, copy=True)
    B = np.array(B, dtype=np.float32, copy=True)
    _sgd_full(X.indptr.astype(np.int64), X.indices.astype(np.int64), X.data.astype(np.float32),
              y.astype(np.int32), ntok.astype(np.int64), A, B, np.float32(lr), int(epochs), 100)
    return A, B

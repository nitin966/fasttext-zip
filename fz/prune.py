"""Vocabulary pruning (Sec. 3.3).

norm:  keep the K rows (words + n-gram buckets) with the largest L2 norm (upstream fastText).
cover: the paper's online greedy max-cover: scan the training documents; if a document
       contains no retained feature, retain its highest-norm feature; then fill up to K
       with the highest-norm features not yet picked. (If covering needs more than K
       features, the highest-norm K of them are kept.)
The EOS row is always retained (as upstream does) but never counts as covering a
document, since every line contains it.
"""
from __future__ import annotations

import numba
import numpy as np

from .data import Docs, Model


@numba.njit(cache=True)
def _greedy_cover(indptr, indices, norms, eos):
    n = indptr.size - 1
    kept = np.zeros(norms.size, dtype=np.bool_)
    for i in range(n):
        best, bestn, covered = -1, -1.0, False
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j == eos:
                continue
            if kept[j]:
                covered = True
                break
            if norms[j] > bestn:
                bestn, best = norms[j], j
        if not covered and best >= 0:
            kept[best] = True
    return kept


def select(m: Model, train: Docs, K: int, mode: str = "cover") -> np.ndarray:
    norms = np.linalg.norm(m.A, axis=1).astype(np.float32)
    eos = m.words.index("</s>") if "</s>" in m.words else -1
    keep = np.zeros(norms.size, dtype=bool)
    if eos >= 0:
        keep[eos] = True
    order = np.argsort(-norms, kind="stable")
    if mode == "cover":
        cov = _greedy_cover(train.X.indptr, train.X.indices, norms, eos)
        cov[eos] = False
        cidx = np.flatnonzero(cov)
        budget = K - int(keep.sum())
        if cidx.size > budget:
            cidx = cidx[np.argsort(-norms[cidx], kind="stable")[:budget]]
        keep[cidx] = True
    elif mode != "norm":
        raise ValueError(mode)
    need = K - int(keep.sum())
    if need > 0:
        cand = order[~keep[order]][:need]
        keep[cand] = True
    return keep

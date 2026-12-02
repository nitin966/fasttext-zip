"""Load fastText exports (see `fasttext_zip export` / `fasttext_zip ids`) and evaluate.

A document is represented exactly as fastText sees it: the list of input-matrix rows
(word ids + hashed word-n-gram ids + EOS) produced by Dictionary::getLine. The hidden
vector is the mean of those rows; the prediction is argmax(B h) (softmax loss).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Model:
    A: np.ndarray          # (rows, d) input matrix: words then n-gram buckets
    B: np.ndarray          # (nlabels, d) output matrix
    nwords: int
    nlabels: int
    bucket: int
    words: list[str]
    word_counts: np.ndarray
    labels: list[str]

    @property
    def dim(self) -> int:
        return self.A.shape[1]


def load_model(prefix: str) -> Model:
    meta = dict(l.rstrip("\n").split("\t") for l in open(prefix + ".meta.tsv"))
    rows, d, nl = int(meta["rows"]), int(meta["dim"]), int(meta["nlabels"])
    A = np.fromfile(prefix + ".input.f32", dtype=np.float32).reshape(rows, d)
    B = np.fromfile(prefix + ".output.f32", dtype=np.float32).reshape(nl, d)
    words, counts, labels = [], [], []
    with open(prefix + ".vocab.tsv", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            t, w, c = line.rstrip("\n").split("\t")
            if t == "w":
                words.append(w)
                counts.append(int(c))
            else:
                labels.append(w)
    return Model(A, B, int(meta["nwords"]), nl, int(meta["bucket"]), words,
                 np.asarray(counts, dtype=np.int64), labels)


@dataclass
class Docs:
    X: sp.csr_matrix       # (ndocs, rows) feature counts (duplicates summed)
    y: np.ndarray          # first label of each doc (-1 if none)
    ntokens: np.ndarray    # fastText's per-line token count (drives the lr schedule)

    @property
    def lengths(self) -> np.ndarray:
        return np.asarray(self.X.sum(axis=1)).ravel()


def _parse_ids(path: str, nrows: int) -> Docs:
    raw = np.fromfile(path, dtype=np.int32)
    ntok, y, indptr, idx_chunks = [], [], [0], []
    pos, n = 0, raw.size
    while pos < n:
        ntok.append(raw[pos]); nl = raw[pos + 1]
        y.append(raw[pos + 2] if nl > 0 else -1)
        pos += 2 + nl
        nw = raw[pos]; pos += 1
        idx_chunks.append(raw[pos:pos + nw]); pos += nw
        indptr.append(indptr[-1] + nw)
    indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, np.int32)
    data = np.ones(indices.size, dtype=np.float32)
    X = sp.csr_matrix((data, indices, np.asarray(indptr, dtype=np.int64)),
                      shape=(len(y), nrows))
    X.sum_duplicates()
    return Docs(X, np.asarray(y, dtype=np.int32), np.asarray(ntok, dtype=np.int64))


def load_docs(path: str, nrows: int) -> Docs:
    cache = path + ".npz"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        z = np.load(cache)
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return Docs(X, z["y"], z["ntokens"])
    docs = _parse_ids(path, nrows)
    np.savez(cache, data=docs.X.data, indices=docs.X.indices, indptr=docs.X.indptr,
             shape=np.asarray(docs.X.shape), y=docs.y, ntokens=docs.ntokens)
    return docs


def restrict(docs: Docs, keep: np.ndarray) -> Docs:
    """Drop features not in `keep` (bool mask over rows), as a pruned dictionary does."""
    X = docs.X @ sp.diags(keep.astype(np.float32))
    X.eliminate_zeros()
    return Docs(X.tocsr(), docs.y, docs.ntokens)


def hidden(docs: Docs, A: np.ndarray) -> np.ndarray:
    """Mean of the input rows of each document (fastText Model::computeHidden)."""
    L = docs.lengths
    H = np.asarray(docs.X @ A, dtype=np.float32)
    nz = L > 0
    H[nz] /= L[nz, None].astype(np.float32)
    return H


def accuracy(docs: Docs, A: np.ndarray, B: np.ndarray) -> float:
    """P@1 as reported by `fasttext test`: docs without labels or features are skipped."""
    valid = (docs.y >= 0) & (docs.lengths > 0)
    H = hidden(docs, A)[valid]
    pred = np.argmax(H @ B.T, axis=1)
    return float(np.mean(pred == docs.y[valid]))


def coverage(docs: Docs, keep: np.ndarray) -> float:
    """Fraction of docs with at least one retained feature."""
    has = (docs.X @ keep.astype(np.float32)) > 0
    return float(np.mean(has))

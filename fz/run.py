"""One FastText.zip compression experiment: [prune] -> quantize A -> [retrain B] -> eval."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import bloom as bloom_mod
from . import data, prune, quant, train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["ag_news", "amazon_review_full", "amazon_review_polarity", "dbpedia",
            "sogou_news", "yahoo_answers", "yelp_review_full", "yelp_review_polarity"]
SHORT = dict(zip(DATASETS, ["AG", "Amz. f.", "Amz. p.", "DBP", "Sogou", "Yah.", "Yelp f.", "Yelp p."]))


@lru_cache(maxsize=2)
def load(dataset: str, tag: str = "d8_b1000000_ng2_e5"):
    c = os.path.join(ROOT, "results", "cache", tag, dataset)
    m = data.load_model(c)
    tr = data.load_docs(c + ".train.i32", m.A.shape[0])
    te = data.load_docs(c + ".test.i32", m.A.shape[0])
    return m, tr, te


def _project(docs: data.Docs, row_map: np.ndarray, ncols: int) -> data.Docs:
    """Re-index document features through row_map (row -> compact column, -1 = dropped)."""
    import scipy.sparse as sp
    ok = np.flatnonzero(row_map >= 0)
    P = sp.csr_matrix((np.ones(ok.size, np.float32), (ok, row_map[ok])),
                      shape=(row_map.size, ncols))
    X = (docs.X @ P).tocsr()
    X.eliminate_zeros()
    return data.Docs(X, docs.y, docs.ntokens)


def experiment(dataset: str, method: str | None = "pq", k: int = 4, norm: bool = True,
               norm_mode: str = "loguniform", retrain_epochs: int = 0, retrain_lr: float = 0.1,
               cutoff: int | None = None, prune_mode: str = "cover", finetune_epochs: int = 0,
               max_points=None, seed: int = 1234, tag: str = "d8_b1000000_ng2_e5",
               bloom: bool = False) -> dict:
    """[prune (+ id list or Bloom filter)] -> [fine-tune A,B] -> quantize A -> [retrain B] -> eval.

    finetune_epochs: upstream `quantize -retrain` (pruned input rows and B trained jointly
    before quantization). retrain_epochs: bottom-up retraining of B on the quantized A.
    """
    m, tr, te = load(dataset, tag)
    A, B = m.A, m.B
    rows = A.shape[0]
    keep, dict_bytes = None, 0
    if cutoff and cutoff < rows:
        keep = prune.select(m, tr, cutoff, prune_mode)
        K = int(keep.sum())
        if bloom:
            Asub, row_map, mbits = bloom_mod.bloom_table(A, keep)
            dict_bytes = mbits // 8
        else:
            kept = np.flatnonzero(keep)
            row_map = np.full(rows, -1, dtype=np.int64)
            row_map[kept] = np.arange(K)
            Asub = A[kept]
            dict_bytes = 4 * K
        tr, te = _project(tr, row_map, Asub.shape[0]), _project(te, row_map, Asub.shape[0])
    else:
        Asub = A
    if finetune_epochs:
        Asub, B = train.retrain_full(tr.X, tr.y, tr.ntokens, Asub, B, retrain_lr, finetune_epochs)
    if method is None:
        Ahat, code_bytes, book = Asub, Asub.size * 4, 0
    else:
        q = quant.quantize(Asub, method, k, norm, norm_mode, max_points=max_points, seed=seed)
        Ahat, code_bytes, book = q.Ahat, q.code_bytes, q.codebook_bytes
    if retrain_epochs:
        H = data.hidden(tr, Ahat)
        B = train.retrain_output(H, tr.y, tr.ntokens, tr.lengths, B, retrain_lr, retrain_epochs)
    acc = data.accuracy(te, Ahat, B)
    nkept = int(keep.sum()) if keep is not None else rows
    size = code_bytes + book + B.size * 4 + dict_bytes
    cov = float(np.mean(te.lengths > 0)) if keep is not None else 1.0
    return dict(dataset=dataset, method=method or "full", k=k, norm=norm, norm_mode=norm_mode,
                retrain=retrain_epochs, finetune=finetune_epochs, cutoff=cutoff or 0,
                prune=prune_mode if keep is not None else "", bloom=bloom, acc=acc, size=size,
                rows=nkept, test_coverage=cov)

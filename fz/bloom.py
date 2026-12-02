"""Bloom-filter dictionary (Sec. 3.3, Table 8) -- an interpretation, the paper gives one sentence.

Without Bloom (Table 6): the K kept bucket ids are stored as a sorted int32 list
(4 bytes each, binary search at test time) next to their codes -> exact lookup.

With Bloom: no id list. Membership is tested with a Bloom filter (m bits, h hashes) and the
code of a feature is read from slot hash(feature) mod K of the code table. Errors:
  * collisions: kept features sharing a slot share one code (we store the highest-norm one);
  * false positives: a pruned feature passing the filter reads the code of its slot.
Calibration: the paper's sizes (830K at K=200K with k=2) imply ~9.6 bits per key, i.e. a
~1% false-positive filter, so we use 10 bits/key and the optimal h = 7.
"""
from __future__ import annotations

import numpy as np

BITS_PER_KEY = 10
NHASH = 7
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(x: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64 finalizer of (x + seed)."""
    with np.errstate(over="ignore"):
        z = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15) * np.uint64(seed + 1)) & _M64
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def bloom_member(keep: np.ndarray, bits_per_key=BITS_PER_KEY, nhash=NHASH) -> tuple[np.ndarray, int]:
    """Return (passes_filter mask over all rows, filter size in bits)."""
    ids = np.arange(keep.size, dtype=np.uint64)
    K = int(keep.sum())
    m = max(64, bits_per_key * K)
    bits = np.zeros(m, dtype=bool)
    hs = [(_mix(ids, s) % np.uint64(m)).astype(np.int64) for s in range(nhash)]
    for h in hs:
        bits[h[keep]] = True
    passes = np.ones(keep.size, dtype=bool)
    for h in hs:
        passes &= bits[h]
    return passes, m


def slot_of(nrows: int, K: int) -> np.ndarray:
    return (_mix(np.arange(nrows, dtype=np.uint64), 1000) % np.uint64(K)).astype(np.int64)


def bloom_table(A: np.ndarray, keep: np.ndarray):
    """Build the K-slot code table. Returns (slot_vectors (K,d), row->slot map or -1, bits)."""
    K = int(keep.sum())
    passes, m = bloom_member(keep)
    slot = slot_of(A.shape[0], K)
    norms = np.linalg.norm(A, axis=1)
    kept = np.flatnonzero(keep)
    # highest-norm kept feature wins its slot
    order = kept[np.argsort(norms[kept], kind="stable")]
    table = np.zeros((K, A.shape[1]), dtype=np.float32)
    table[slot[order]] = A[order]           # later (larger-norm) writes win
    row_slot = np.where(passes, slot, -1)
    return table, row_slot, m

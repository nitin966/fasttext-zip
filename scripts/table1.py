"""Table 1: rank of words by 'entropy' and by embedding norm on Amazon full.

Finding: the paper's 'entropy' ranks coincide with frequency ranks (e.g. worthless 1757,
poorly 716, worst 402 match exactly), so the entropy criterion is computed here as the
frequency rank in the fastText vocabulary (which is sorted by count).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fz.data import load_model  # noqa: E402
from fz.run import ROOT  # noqa: E402

PAPER = [(".", 1, 354), (",", 2, 176), ("the", 3, 179), ("and", 4, 1639), ("i", 5, 2374),
         ("a", 6, 970), ("to", 7, 1775), ("it", 8, 1956), ("of", 9, 2815), ("this", 10, 3275),
         ("mediocre", 1399, 1), ("disappointing", 454, 2), ("so-so", 2809, 3), ("lacks", 1244, 4),
         ("worthless", 1757, 5), ("dreadful", 4358, 6), ("drm", 6395, 7), ("poorly", 716, 8),
         ("uninspired", 4245, 9), ("worst", 402, 10)]

m = load_model(os.path.join(ROOT, "results", "cache", "d8_b1000000_ng2_e5", "amazon_review_full"))
n = np.linalg.norm(m.A[:m.nwords], axis=1)
norm_rank = np.empty(m.nwords, int)
norm_rank[np.argsort(-n, kind="stable")] = np.arange(1, m.nwords + 1)
idx = {w: i for i, w in enumerate(m.words)}
lines = ["| word | paper entropy rank | ours (freq rank) | paper norm rank | ours norm rank |",
         "|---|---|---|---|---|"]
for w, pe, pn in PAPER:
    i = idx[w]
    lines.append(f"| {w} | {pe} | {i + 1} | {pn} | {norm_rank[i]} |")
lines.append("")
lines.append("Our top-10 by norm: " + ", ".join(m.words[i] for i in np.argsort(-n)[:10]))
md = "\n".join(lines)
print(md)
open(os.path.join(ROOT, "results", "table1.md"), "w").write(md + "\n")

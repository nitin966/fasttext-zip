"""Table 5: LSH / PQ / OPQ x k in {8,4,2} x {raw, norm}, d=8, no pruning.

Usage: python scripts/table5.py <dataset> [norm_mode] [max_points|all]
Writes results/table5/<dataset>.tsv (one row per config, with and without retraining).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fz.run import ROOT, experiment  # noqa: E402

ds = sys.argv[1]
norm_mode = sys.argv[2] if len(sys.argv) > 2 else "loguniform"
# max_points: k-means training points per centroid. None = all rows; 256 = faiss default
# subsample (65,536 points), which reproduces the paper's unstable no-norm rows.
max_points = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "all" else None
out = os.path.join(ROOT, "results", "table5" if max_points is None else f"table5_mp{max_points}")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"{ds}.tsv")
cols = ["dataset", "method", "k", "norm", "norm_mode", "retrain", "acc", "size"]
with open(path, "w") as f:
    f.write("\t".join(cols) + "\n")
    r = experiment(ds, None)
    f.write("\t".join(str(r[c]) for c in cols) + "\n")
    for method in ["lsh", "pq", "opq"]:
        for k in [8, 4, 2]:
            for norm in [False, True]:
                for rt in [0, 1]:
                    t = time.time()
                    r = experiment(ds, method, k, norm, norm_mode, retrain_epochs=rt, max_points=max_points)
                    f.write("\t".join(str(r[c]) for c in cols) + "\n")
                    f.flush()
                    print(f"{ds} {method} k={k} norm={norm} rt={rt} acc={r['acc']*100:.2f} "
                          f"({time.time()-t:.0f}s)", flush=True)

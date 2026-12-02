"""Table 6: NPQ with k in {8,4,2} x pruning cutoff in {none, 200K, 100K, 50K, 10K}, d=8.

Usage: python scripts/table6.py <dataset> [prune_mode] [norm_mode]
Writes results/table6/<dataset>.<prune_mode>.tsv (with and without retraining).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fz.run import ROOT, experiment  # noqa: E402

ds = sys.argv[1]
prune_mode = sys.argv[2] if len(sys.argv) > 2 else "cover"
norm_mode = sys.argv[3] if len(sys.argv) > 3 else "loguniform"
out = os.path.join(ROOT, "results", "table6")
os.makedirs(out, exist_ok=True)
cols = ["dataset", "k", "cutoff", "prune", "retrain", "finetune", "acc", "size", "rows", "test_coverage"]
with open(os.path.join(out, f"{ds}.{prune_mode}.tsv"), "w") as f:
    f.write("\t".join(cols) + "\n")
    for k in [8, 4, 2]:
        for co in [0, 200000, 100000, 50000, 10000]:
            for rt, ft in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                if ft and not co:
                    continue  # fine-tuning only applies after pruning (as upstream)
                t = time.time()
                r = experiment(ds, "pq", k, True, norm_mode, retrain_epochs=rt,
                               cutoff=co or None, prune_mode=prune_mode, finetune_epochs=ft)
                f.write("\t".join(str(r[c]) for c in cols) + "\n")
                f.flush()
                print(f"{ds} k={k} co={co} rt={rt} ft={ft} acc={r['acc']*100:.2f} "
                      f"size={r['size']/1e3:.0f}K cov={r['test_coverage']:.3f} ({time.time()-t:.0f}s)",
                      flush=True)

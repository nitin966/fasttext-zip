"""Table 8 (NPQ d=8 k=2, with / without Bloom filter) and Table 2 (<= 64/32/16 KiB models).

Usage: python scripts/table8_2.py <dataset> [table8|table2|both]
Writes results/table8/<dataset>.tsv and results/table2/<dataset>.tsv.

Table 2 ("k = 1, hashing and an extreme pruning"): for each budget we take the largest K
whose total size fits, under each storage option (norm byte or not; sorted id list or
Bloom filter), and fine-tune + retrain as in Table 6.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fz.bloom import BITS_PER_KEY  # noqa: E402
from fz.quant import KSUB  # noqa: E402
from fz.run import ROOT, experiment, load  # noqa: E402

ds = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else "both"


def emit(path, cols, rows):
    with open(path, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")


if which in ("table8", "both"):
    os.makedirs(os.path.join(ROOT, "results", "table8"), exist_ok=True)
    cols = ["dataset", "cutoff", "bloom", "retrain", "finetune", "acc", "size", "rows"]
    rows = []
    for co in [200000, 100000, 50000, 10000]:
        for bl in [False, True]:
            for ft in [0, 1]:
                t = time.time()
                r = experiment(ds, "pq", 2, True, retrain_epochs=1, cutoff=co, bloom=bl,
                               finetune_epochs=ft)
                rows.append(r)
                print(f"T8 {ds} co={co} bloom={bl} ft={ft} acc={r['acc']*100:.2f} "
                      f"size={r['size']/1024:.0f}KiB ({time.time()-t:.0f}s)", flush=True)
    emit(os.path.join(ROOT, "results", "table8", f"{ds}.tsv"), cols, rows)

if which in ("table2", "both"):
    os.makedirs(os.path.join(ROOT, "results", "table2"), exist_ok=True)
    m, _, _ = load(ds)
    d, L = m.dim, m.nlabels
    cols = ["dataset", "budget", "norm", "bloom", "cutoff", "finetune", "acc", "size", "rows"]
    rows = []
    for budget in [64, 32, 16]:
        for norm in [True, False]:
            for bl in [False, True]:
                fixed = KSUB * d * 4 + (KSUB * 4 if norm else 0) + L * d * 4
                per = (1 + int(norm)) + (BITS_PER_KEY / 8 if bl else 4)
                K = int((budget * 1024 - fixed - 8) // per)
                if K < KSUB:
                    continue
                for ft in [1, 5]:
                    t = time.time()
                    r = experiment(ds, "pq", 1, norm, retrain_epochs=1, cutoff=K, bloom=bl,
                                   finetune_epochs=ft)
                    r["budget"] = budget
                    assert r["size"] <= budget * 1024, (r["size"], budget)
                    rows.append(r)
                    print(f"T2 {ds} {budget}KiB norm={norm} bloom={bl} K={K} ft={ft} "
                          f"acc={r['acc']*100:.2f} size={r['size']/1024:.1f}KiB ({time.time()-t:.0f}s)",
                          flush=True)
    emit(os.path.join(ROOT, "results", "table2", f"{ds}.tsv"), cols, rows)

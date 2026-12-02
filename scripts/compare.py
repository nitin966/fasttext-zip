"""Side-by-side comparison of our results with the paper's tables.

Usage: python scripts/compare.py table5 [retrain]      (retrain: 0 or 1, default 0)
       python scripts/compare.py table6 [retrain] [finetune] [prune_mode]
Prints paper / ours / diff per cell and the mean absolute difference, and writes
results/compare_<table>_rt<retrain>.md.
"""
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = ["ag_news", "amazon_review_full", "amazon_review_polarity", "dbpedia",
      "sogou_news", "yahoo_answers", "yelp_review_full", "yelp_review_polarity"]
SHORT = ["AG", "Amz.f", "Amz.p", "DBP", "Sogou", "Yah.", "Yelp.f", "Yelp.p"]


def tsv(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def human(nbytes):
    # The paper's sizes are binary units (KiB / MiB), verified on the pruned rows of Table 6.
    nbytes = float(nbytes)
    return f"{nbytes/2**20:.1f}M" if nbytes >= 2**20 else f"{nbytes/2**10:.0f}K"


def table(rows_paper, key_paper, ours, key_ours, title, retrain):
    out = [f"## {title} (ours: retrain={retrain})", "",
           "| config | " + " | ".join(SHORT) + " | mean abs diff |",
           "|---" * (len(SHORT) + 2) + "|"]
    diffs_all = []
    configs = []
    for r in rows_paper:
        kk = key_paper(r)
        if kk not in configs:
            configs.append(kk)
    for kk in configs:
        cells, diffs = [], []
        for d in DS:
            p = next((r for r in rows_paper if key_paper(r) == kk and r["dataset"] == d), None)
            o = ours.get((kk, d))
            if p is None or o is None:
                cells.append(f"{p['acc'] if p else '?'} / –")
                continue
            oa = float(o["acc"]) * 100
            diff = oa - float(p["acc"])
            diffs.append(abs(diff))
            cells.append(f"{p['acc']} / {oa:.1f} ({diff:+.1f}) <br>{p['size']} / {human(o['size'])}")
        diffs_all += diffs
        mad = f"{sum(diffs)/len(diffs):.2f}" if diffs else "–"
        out.append(f"| {' '.join(x for x in kk if x)} | " + " | ".join(cells) + f" | {mad} |")
    out += ["", f"Overall mean |paper − ours| = {sum(diffs_all)/max(len(diffs_all),1):.2f} points "
            f"over {len(diffs_all)} cells. Cell format: paper / ours (diff), then paper size / our size.", ""]
    return "\n".join(out)


def main():
    which = sys.argv[1]
    rt = sys.argv[2] if len(sys.argv) > 2 else "0"
    if which == "table5":
        paper = tsv(os.path.join(ROOT, "paper", "table5.tsv"))
        ours = {}
        sub = sys.argv[3] if len(sys.argv) > 3 else "table5"
        for f in glob.glob(os.path.join(ROOT, "results", sub, "*.tsv")):
            for r in tsv(f):
                norm = "1" if r["norm"] == "True" else "0"
                if r["method"] == "full":
                    ours[(("full", "", "0"), r["dataset"])] = r
                elif r["retrain"] == rt:
                    ours[((r["method"], r["k"], norm), r["dataset"])] = r
        md = table(paper, lambda r: (r["method"], r["k"], r["norm"]), ours, None,
                   f"Table 5 — LSH / PQ / OPQ (d=8, no pruning; {sub})", rt)
        which = sub
    elif which == "table6":
        ft = sys.argv[3] if len(sys.argv) > 3 else "0"
        mode = sys.argv[4] if len(sys.argv) > 4 else "cover"
        paper = tsv(os.path.join(ROOT, "paper", "table6.tsv"))
        ours = {}
        for f in glob.glob(os.path.join(ROOT, "results", "table6", f"*.{mode}.tsv")):
            for r in tsv(f):
                if r["retrain"] == rt and (r.get("finetune", "0") == ft or r["cutoff"] == "0"):
                    ours[((r["k"], r["cutoff"]), r["dataset"])] = r
        md = table(paper, lambda r: (r["k"], r["cutoff"]), ours, None,
                   f"Table 6 — NPQ x pruning cutoff (prune={mode}, finetune={ft})", rt)
        which = f"table6_ft{ft}"
    else:
        raise SystemExit(which)
    print(md)
    with open(os.path.join(ROOT, "results", f"compare_{which}_rt{rt}.md"), "w") as f:
        f.write(md)


if __name__ == "__main__":
    main()

"""Compare Tables 8 and 2 with the paper; writes results/compare_table8.md, compare_table2.md."""
import csv, glob, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = ["ag_news", "amazon_review_full", "amazon_review_polarity", "dbpedia", "sogou_news",
      "yahoo_answers", "yelp_review_full", "yelp_review_polarity"]
SH = ["AG", "Amz.f", "Amz.p", "DBP", "Sogou", "Yah.", "Yelp.f", "Yelp.p"]
tsv = lambda p: list(csv.DictReader(open(p), delimiter="\t"))
kib = lambda b: f"{float(b)/1024:.0f}K" if float(b) < 2**20 else f"{float(b)/2**20:.1f}M"

def t8(ft):
    paper = tsv(f"{ROOT}/paper/table8.tsv")
    ours = {(r["dataset"], r["cutoff"], r["bloom"] == "True", r["finetune"]): r
            for f in glob.glob(f"{ROOT}/results/table8/*.tsv") for r in tsv(f)}
    out = [f"## Table 8 — NPQ d=8 k=2, id list vs Bloom (ours: retrain=1, finetune={ft})", "",
           "| Bloom | co | " + " | ".join(SH) + " | MAD |", "|---" * 11 + "|"]
    alld = []
    for bl in ["0", "1"]:
        for co in ["200000", "100000", "50000", "10000"]:
            cells, ds_ = [], []
            for d in DS:
                p = next(r for r in paper if r["bloom"] == bl and r["cutoff"] == co and r["dataset"] == d)
                o = ours[(d, co, bl == "1", ft)]
                diff = float(o["acc"]) * 100 - float(p["acc"]); ds_.append(abs(diff))
                cells.append(f"{p['acc']} / {float(o['acc'])*100:.1f} ({diff:+.1f}) <br>{p['size']} / {kib(o['size'])}")
            alld += ds_
            out.append(f"| {'x' if bl == '1' else ''} | {int(co)//1000}K | " + " | ".join(cells) + f" | {sum(ds_)/8:.2f} |")
    out += ["", f"Overall mean |paper − ours| = {sum(alld)/len(alld):.2f} over {len(alld)} cells.", ""]
    return "\n".join(out)

def t2():
    paper = {r["dataset"]: r for r in tsv(f"{ROOT}/paper/table2.tsv")}
    ours = [r for f in glob.glob(f"{ROOT}/results/table2/*.tsv") for r in tsv(f)]
    out = ["## Table 2 — tiny models (k=1). Ours: norm byte + sorted id list, finetune=5 epochs, retrain=1", "",
           "| dataset | full (paper/ours) | 64KiB | 32KiB | 16KiB |", "|---|---|---|---|---|"]
    base = {r["dataset"]: r for f in glob.glob(f"{ROOT}/results/table5/*.tsv") for r in tsv(f) if r["method"] == "full"}
    diffs = {64: [], 32: [], 16: []}
    for d in DS:
        cells = [f"{paper[d]['full']} / {float(base[d]['acc'])*100:.1f}"]
        for b in [64, 32, 16]:
            o = next(r for r in ours if r["dataset"] == d and r["budget"] == str(b) and r["norm"] == "True"
                     and r["bloom"] == "False" and r["finetune"] == "5")
            p = float(paper[d][f"{b}KiB"]); oa = float(o["acc"]) * 100; diffs[b].append(oa - p)
            cells.append(f"{p} / {oa:.1f} ({oa-p:+.1f}) K={o['rows']}")
        out.append(f"| {d} | " + " | ".join(cells) + " |")
    out += ["", "Mean signed diff (ours − paper): " + ", ".join(f"{b}KiB {sum(v)/len(v):+.2f}" for b, v in diffs.items()), ""]
    return "\n".join(out)

for name, md in [("table8", t8("0") + "\n" + t8("1")), ("table2", t2())]:
    print(md); open(f"{ROOT}/results/compare_{name}.md", "w").write(md)

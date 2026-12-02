"""Parse Tables 2, 5, 6, 8 of arXiv:1612.03651 from the pdf text into paper/*.tsv."""
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lines = open(os.path.join(ROOT, "paper", "1612.03651.txt")).read().split("\n")
DS = ["ag_news", "amazon_review_full", "amazon_review_polarity", "dbpedia",
      "sogou_news", "yahoo_answers", "yelp_review_full", "yelp_review_polarity"]
CELL = re.compile(r"(\d+(?:\.\d+)?) (\d+(?:\.\d+)?[MK])")

def between(start, end):
    i = next(n for n, l in enumerate(lines) if l.startswith(start))
    j = next(n for n in range(i, len(lines)) if lines[n].startswith(end))
    return lines[i + 1:j]

def cells(l):
    t = l.split(); c = list(zip(t[-16::2], t[-15::2])); pre = t[:-16]
    assert all(re.fullmatch(r"[\d.]+", a) and re.fullmatch(r"[\d.]+[MK]", b) for a, b in c), l
    return c, pre

def write(name, header, rows):
    with open(os.path.join(ROOT, "paper", name), "w") as f:
        f.write("\t".join(header + ["dataset", "acc", "size"]) + "\n")
        for keys, c in rows:
            for d, (a, s) in zip(DS, c):
                f.write("\t".join(keys + [d, a, s]) + "\n")

rows = []
for l in between("Quant. k norm AG", "Table 5:"):
    c, pre = cells(l)
    meth = pre[0].rstrip(",").lower(); k = pre[1] if len(pre) > 1 and pre[1].isdigit() else ""
    rows.append(([pre[0].lower() if not k else meth, k, "1" if "x" in pre else "0"], c))
write("table5.tsv", ["method", "k", "norm"], rows)

rows = []
for l in between("k co AG", "Table 6:"):
    c, pre = cells(l)
    if pre[0] == "full,": continue
    co = pre[1].replace("K", "000") if pre[1] != "full" else "0"
    rows.append(([pre[0], co], c))
write("table6.tsv", ["k", "cutoff"], rows)

rows = []
for l in between("Quant. Bloom co AG", "Table 8:"):
    c, pre = cells(l)
    if pre[0].startswith("full"): continue
    rows.append((["1" if "x" in pre else "0", pre[-1].replace("K", "000")], c))
write("table8.tsv", ["bloom", "cutoff"], rows)

names = {"AG": "ag_news", "Amazon full": "amazon_review_full", "Amazon pol.": "amazon_review_polarity",
         "DBPedia": "dbpedia", "Sogou": "sogou_news", "Yahoo": "yahoo_answers", "Yelp full": "yelp_review_full",
         "Yelp pol.": "yelp_review_polarity"}
with open(os.path.join(ROOT, "paper", "table2.tsv"), "w") as f:
    f.write("dataset\tfull_size\tfull\t64KiB\t32KiB\t16KiB\n")
    for l in between("Dataset full 64KiB", "Average diff"):
        m = re.match(r"(.+?) (\d+M) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)$", l)
        f.write("\t".join([names[m.group(1)]] + list(m.groups()[1:])) + "\n")

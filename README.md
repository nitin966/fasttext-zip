# Reproducing FastText.zip (Joulin et al., 2016 — arXiv:1612.03651)

Reproduction of the small-dataset experiments (Tables 1, 2, 5, 6, 7, 8) on the 8 Zhang et al.
(2015) datasets. FlickrTag (Tables 3, 4, 9) is not reproduced: YFCC100M needs separate access
and the paper does not specify its preprocessing.

## Results at a glance

Mean |paper − ours| in accuracy points, per table, with the setting that matches the paper:

| Table | What | Mean abs. diff | Sizes |
|---|---|---|---|
| 5 "full" | baseline models | 0.13 | match (MB) |
| 5 | PQ / OPQ / LSH with norm byte (the paper's method) | 0.06 – 0.19 per row | match |
| 5 | PQ without norm (faiss-default k-means sample) | 0.16 – 0.28 per row | match |
| 5 | OPQ / LSH without norm | 0.2 – 1.2 per row (seed-sensitive) | match |
| 6 | NPQ × pruning cutoff (120 cells) | **0.19** | match to the KiB |
| 7 | = Table 6 k=4 rows | (same) | match |
| 8 | id list vs Bloom filter (64 cells) | **0.22** | match to the KiB |
| 2 | ≤ 64 / 32 KiB models | mean signed diff −0.01 / +0.01 | by construction |
| 2 | ≤ 16 KiB models | −0.8 (Yahoo outlier, see below) | by construction |
| 1 | entropy vs norm ranking | 8/10 top-norm words recovered | – |

Full side-by-side tables (paper / ours / diff, paper size / our size) are in
`results/compare_*.md`:
- Table 5: `compare_table5_mp256_rt0.md` (paper-faithful), `compare_table5_rt0.md` (k-means on all rows)
- Table 6: `compare_table6_ft1_rt1.md`
- Table 8 and Table 2: `compare_table8.md`, `compare_table2.md`
- Table 1: `table1.md`

Remaining gaps are mostly the baseline itself. Our Yahoo / Yelp full / Amazon full baselines
come out 0.2–0.4 above the paper's, and that offset carries into every compressed row. AG
accuracy also varies by ±0.1–0.3 across seeds (7,600 test documents).

## What the paper leaves out, and what we found

1. **Epochs: 5, not 10.** The paper says 10 epochs, but fastText's default of 5 is what
   reproduces the "full" rows: epoch 5 is within 0.13 on average, epoch 10 is off by up to
   1.3 (`results/full_*.tsv`).
2. **Bigrams and 1M buckets** (`-wordNgrams 2 -bucket 1000000 -dim 8 -lr 0.1 -minCount 1`).
   These are inferred from the model sizes. AG's `.bin` is 36,840,673 bytes, against "36M"
   in the paper.
3. **Sizes are in KiB / MiB.** They count rows × (k + 1 norm byte) + 4 bytes per kept id
   (or the Bloom bits) + codebooks + B. Dictionary strings are not counted, because the
   paper hashes words.
4. **The norm must be quantized in log space.** Upstream `fasttext quantize -qnorm` uses a
   256-level k-means on raw norms, which loses 0.2–0.3 points on AG. With 256 levels evenly
   spaced in log-norm, NPQ becomes lossless, as the paper reports.
5. **The no-norm rows use subsampled k-means.** faiss's default sample of 256 points per
   centroid reproduces the paper's no-norm numbers, including the DBPedia PQ k=2 outlier
   (paper 87.1, ours 86.6; it is 96.5 when k-means is fit on all rows). That cell swings
   between 86.6 and 93.5 across k-means seeds.
6. **Pipeline:**
   - **Table 5:** quantize A, no retraining.
   - **Tables 6, 8 and 2:** prune (greedy max-cover by norm) → fine-tune the kept rows and B
     for one epoch (upstream `-retrain`) → NPQ → retrain B with A frozen (the paper's
     bottom-up step).
   - Without the fine-tuning step, Table 8's Bloom rows are off by 1.6 points on average.
7. **Bloom filter** (the paper describes it in one sentence). Our interpretation: 10
   bits/key (~1% false positives; this matches the paper's sizes exactly), and codes stored
   in a K-slot table indexed by a hash of the feature, with no id list. Colliding slots get
   fixed by fine-tuning.
8. **"Entropy" ranking in Table 1 is frequency rank.** For example, worthless 1757,
   poorly 716 and worst 402 equal the frequency ranks exactly.
9. **Table 2 storage choice.** The paper just says "k=1, hashing, extreme pruning". At 64 and
   32 KiB, norm byte + id list matches on average. At 16 KiB, the option with no norm byte
   plus a Bloom filter fits about 3× more features and matches better: Amazon polarity 89.4
   vs 89.3. The paper's Yahoo 16 KiB value (69.2, higher than its own 32 KiB value of 69.0)
   is not reproduced: we get about 64 at best.

## Layout

| Path | Purpose |
|---|---|
| `scripts/get_data.sh` | download + fastText `normalize_text` preprocessing (fixed shuffle seed) |
| `scripts/train_full.sh` | baseline models (`EPOCH=5 scripts/train_full.sh`) |
| `scripts/export_all.sh` | export matrices / vocab / per-document feature ids |
| `scripts/table1.py`, `table5.py`, `table6.py`, `table8_2.py` | experiment grids |
| `scripts/paper_tables.py` | parse the paper's tables from `paper/1612.03651.txt` into `paper/*.tsv` |
| `scripts/compare.py`, `compare_8_2.py` | side-by-side comparisons |
| `fz/` | quantizers (PQ/OPQ/LSH + norm), pruning, Bloom, fastText-exact SGD (numba), evaluation |
| `patches/fasttext-zip.patch` | our patch to upstream fastText @ `1142dc4` (`third_party/` is gitignored) |

Patches to fastText (branch `fasttext-zip-paper`, built as `fasttext_zip`):
- `quantize -retrainOut`: bottom-up retraining of B with the quantized A frozen.
- `export`: dumps the matrices and vocabulary.
- `ids`: dumps the exact per-document feature ids (words + hashed bigrams + EOS) and token
  counts.

Evaluation in Python reproduces `fasttext test` exactly (AG 0.9196 vs 0.920).

## Reproduce

```bash
git clone https://github.com/facebookresearch/fastText third_party/fastText && git -C third_party/fastText checkout 1142dc4 && git -C third_party/fastText apply ../../patches/fasttext-zip.patch
(cd third_party/fastText && make)   # also build the patched binary as fasttext_zip (same sources)
scripts/get_data.sh
EPOCH=5 scripts/train_full.sh
scripts/export_all.sh
python3 -m venv .venv && .venv/bin/pip install numpy scipy faiss-cpu numba
for d in ag_news ...; do .venv/bin/python scripts/table5.py $d loguniform 256; .venv/bin/python scripts/table6.py $d; .venv/bin/python scripts/table8_2.py $d; done
.venv/bin/python scripts/compare.py table5 0 table5_mp256; .venv/bin/python scripts/compare.py table6 1 1; .venv/bin/python scripts/compare_8_2.py
```

Hardware used: 16-core Apple Silicon, 48 GB RAM. The full pipeline takes about 3 hours.

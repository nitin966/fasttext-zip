#!/usr/bin/env bash
# Step 2: train the uncompressed baseline models used in the paper's appendix
# (Table 5 "full"): d=8, lr=0.1, 10 epochs, 1M n-gram buckets.
# wordNgrams=2 is inferred from model sizes (not stated in the paper).
# Usage: train_full.sh [dim] [bucket] [wordNgrams] [tag]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FT="$ROOT/third_party/fastText/fasttext"
DIM="${1:-8}"; BUCKET="${2:-1000000}"; NG="${3:-2}"; TAG="${4:-d${DIM}_b${BUCKET}_ng${NG}_e${EPOCH:-10}}"
MD="$ROOT/results/models/$TAG"; mkdir -p "$MD"
LOG="$ROOT/results/full_$TAG.tsv"
THREADS="${THREADS:-4}"; EPOCH="${EPOCH:-10}"

DATASETS=(ag_news sogou_news dbpedia yelp_review_polarity yelp_review_full
          yahoo_answers amazon_review_full amazon_review_polarity)

run() {
  local d="$1"
  "$FT" supervised -input "$ROOT/data/$d.train" -output "$MD/$d" \
     -dim "$DIM" -lr 0.1 -epoch "$EPOCH" -wordNgrams "$NG" -bucket "$BUCKET" \
     -minCount 1 -thread "$THREADS" -seed 0 -verbose 0
  local acc nw
  acc=$("$FT" test "$MD/$d.bin" "$ROOT/data/$d.test" | awk '/^P@1/{print $2}')
  nw=$("$FT" dump "$MD/$d.bin" dict | head -1)
  printf "%s\t%s\t%s\t%s\n" "$d" "$acc" "$(stat -f %z "$MD/$d.bin")" "$nw" >> "$LOG"
  echo "$d acc=$acc"
}

: > "$LOG"
# 16 cores: run 4 datasets at a time with 4 threads each.
export -f run; export FT ROOT MD DIM NG BUCKET THREADS EPOCH LOG
# Largest datasets first so the long jobs start early.
printf "%s\n" amazon_review_polarity amazon_review_full yahoo_answers yelp_review_full \
  sogou_news yelp_review_polarity dbpedia ag_news | xargs -P 4 -n 1 bash -c 'run "$0"'
sort -o "$LOG" "$LOG"
cat "$LOG"

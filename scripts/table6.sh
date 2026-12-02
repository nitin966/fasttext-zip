#!/usr/bin/env bash
# Table 6: NPQ (PQ with separately-quantized norm) x pruning cutoff, d=8.
# k subquantizers = d / dsub  ->  k=8: dsub=1, k=4: dsub=2, k=2: dsub=4.
# Retraining (upstream -retrain) only applies when a cutoff is set.
# Usage: table6.sh <model_tag> [retrain_epochs]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FT="$ROOT/third_party/fastText/fasttext"
TAG="$1"; REP="${2:-1}"
SRC="$ROOT/results/models/$TAG"
QD="$ROOT/results/models/${TAG}_t6_re${REP}"; mkdir -p "$QD"
LOG="$ROOT/results/table6_${TAG}_re${REP}.tsv"
DIM=8

DATASETS=(ag_news sogou_news dbpedia yelp_review_polarity yelp_review_full
          yahoo_answers amazon_review_full amazon_review_polarity)

job() {
  local d="$1" k="$2" co="$3"
  local dsub=$(( DIM / k )) name="${d}_k${k}_co${co}"
  cp "$SRC/$d.bin" "$QD/$name.bin"
  local extra=()
  if [ "$co" != "full" ]; then extra=(-cutoff "$co" -retrain -epoch "$REP" -lr 0.1); fi
  "$FT" quantize -input "$ROOT/data/$d.train" -output "$QD/$name" -qnorm \
      -dsub "$dsub" -thread 2 "${extra[@]}" -verbose 0 >/dev/null 2>&1
  rm -f "$QD/$name.bin"
  local acc; acc=$("$FT" test "$QD/$name.ftz" "$ROOT/data/$d.test" | awk '/^P@1/{print $2}')
  printf "%s\t%s\t%s\t%s\t%s\n" "$d" "$k" "$co" "$acc" "$(stat -f %z "$QD/$name.ftz")" >> "$LOG"
  echo "$name $acc"
}
export -f job; export FT ROOT SRC QD LOG DIM REP

: > "$LOG"
for d in "${DATASETS[@]}"; do for k in 8 4 2; do for co in full 200000 100000 50000 10000; do
  echo "$d $k $co"; done; done; done | xargs -P 8 -L 1 bash -c 'job "$0" "$1" "$2"'
sort -o "$LOG" "$LOG"

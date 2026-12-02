#!/usr/bin/env bash
# Download the 8 Zhang et al. (2015) datasets and preprocess them exactly like
# fastText's classification-results.sh (normalize_text), with a fixed shuffle seed.
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
OUT="$ROOT/data"
mkdir -p "$RAW"

DATASETS=(ag_news sogou_news dbpedia yelp_review_polarity yelp_review_full
          yahoo_answers amazon_review_full amazon_review_polarity)

myshuf() { perl -MList::Util=shuffle -e 'srand(1); print shuffle(<>);' "$@"; }

normalize_text() {
  tr '[:upper:]' '[:lower:]' | sed -e 's/^/__label__/g' | \
    sed -e "s/'/ ' /g" -e 's/"//g' -e 's/\./ \. /g' -e 's/<br \/>/ /g' \
        -e 's/,/ , /g' -e 's/(/ ( /g' -e 's/)/ ) /g' -e 's/\!/ \! /g' \
        -e 's/\?/ \? /g' -e 's/\;/ /g' -e 's/\:/ /g' | tr -s " " | myshuf
}

prep() {
  local d="$1"
  if [ -f "$OUT/$d.train" ] && [ -f "$OUT/$d.test" ]; then echo "skip $d"; return; fi
  curl -sSf -C - -o "$RAW/${d}_csv.tgz" "https://s3.amazonaws.com/fast-ai-nlp/${d}_csv.tgz"
  tar -xzf "$RAW/${d}_csv.tgz" -C "$RAW"
  normalize_text < "$RAW/${d}_csv/train.csv" > "$OUT/$d.train"
  normalize_text < "$RAW/${d}_csv/test.csv"  > "$OUT/$d.test"
  echo "done $d: $(wc -l < "$OUT/$d.train") train, $(wc -l < "$OUT/$d.test") test"
}

for d in "${DATASETS[@]}"; do prep "$d" & done
wait

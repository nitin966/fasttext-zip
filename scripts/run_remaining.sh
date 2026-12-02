#!/usr/bin/env bash
# Run the remaining grids sequentially: Table 6 -> Tables 8 & 2 -> Table 5 (faiss-default subsample).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
DS="amazon_review_polarity amazon_review_full yahoo_answers sogou_news yelp_review_full yelp_review_polarity dbpedia"
echo "[$(date +%T)] table6 start"
printf "%s\n" $DS | OMP_NUM_THREADS=4 xargs -P 3 -I{} $PY scripts/table6.py {} cover 2>&1 | grep --line-buffered -v WARNING > results/table6.log
echo "[$(date +%T)] table6 done errors=$(grep -ciE 'error|traceback' results/table6.log)"
printf "%s\n" $DS ag_news | OMP_NUM_THREADS=4 xargs -P 3 -I{} $PY scripts/table8_2.py {} both 2>&1 | grep --line-buffered -v WARNING > results/table8_2.log
echo "[$(date +%T)] table8_2 done errors=$(grep -ciE 'error|traceback' results/table8_2.log)"
printf "%s\n" $DS ag_news | xargs -P 3 -I{} $PY scripts/table5.py {} loguniform 256 2>&1 | grep --line-buffered -v WARNING > results/table5_mp256.log
echo "[$(date +%T)] table5_mp256 done errors=$(grep -ciE 'error|traceback' results/table5_mp256.log)"

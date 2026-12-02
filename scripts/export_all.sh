#!/usr/bin/env bash
# Export matrices, vocab and per-document feature ids of the baseline models.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; FT="$ROOT/third_party/fastText/fasttext_zip"
TAG="${1:-d8_b1000000_ng2_e5}"; C="$ROOT/results/cache/$TAG"; mkdir -p "$C"
one() { d="$1"; M="$ROOT/results/models/$TAG/$d.bin"
  "$FT" export "$M" "$C/$d"
  for s in train test; do "$FT" ids "$M" "$ROOT/data/$d.$s" "$C/$d.$s.i32"; done
  "$ROOT/.venv/bin/python" -c "
import sys; sys.path.insert(0,'$ROOT')
from fz.data import *
m=load_model('$C/$d'); te=load_docs('$C/$d.test.i32', m.A.shape[0]); load_docs('$C/$d.train.i32', m.A.shape[0])
print('$d', 'acc=%.4f'%accuracy(te,m.A,m.B), 'rows=%d'%m.A.shape[0], 'nwords=%d'%m.nwords)"; }
export -f one; export FT ROOT TAG C
printf "%s\n" amazon_review_polarity amazon_review_full yahoo_answers yelp_review_full sogou_news yelp_review_polarity dbpedia ag_news | xargs -P 4 -n 1 bash -c 'one "$0"'

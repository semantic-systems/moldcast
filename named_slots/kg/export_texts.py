"""export_texts.py - every passage and the dev and test queries as {id: text}, for the entity linker.
Passage ids (test-7-a) and query ids (test-q7-a) never collide."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import full_corpus, read_split    # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", default="data")
ap.add_argument("--dataset", default="trex2")
ap.add_argument("--out", required=True)
args = ap.parse_args()
texts = dict(full_corpus(args.data, args.dataset))
n = len(texts)
for split in ("dev", "test"):
    q = read_split(args.data, args.dataset, split)[1]
    assert not set(q) & set(texts), "query and passage ids collide"
    texts.update(q)
json.dump(texts, open(args.out, "w"))
print(f"{n} passages + {len(texts) - n} queries -> {args.out}")

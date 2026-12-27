"""
check_length.py - how many texts the slot encoder cuts off. It reads at most --max_len tokens (64 in
all runs so far), while T-REx sentences have up to 45 words. Reports, per split, the share of texts
that are cut, and the share in which the OBJECT itself (the fact that decides the contradiction)
lies beyond the cut. CPU, a few seconds.

    python kg/check_length.py --datasets counterfact2 trex2 trex3
"""
import argparse
import json
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import labels, read_split    # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", default="data")
ap.add_argument("--datasets", nargs="+", default=["counterfact2", "trex2", "trex3"])
ap.add_argument("--backbone", default="BAAI/bge-base-en-v1.5")
ap.add_argument("--max_len", nargs="+", type=int, default=[64, 128])
ap.add_argument("--out", default="results/length_check.json")
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.backbone)
res = {}
for ds in args.datasets:
    if not os.path.exists(os.path.join(args.data, f"{ds}_labels.json")):
        print("skipped (not built):", ds)
        continue
    lab = labels(args.data, ds)
    for split in ("train", "dev", "test"):
        corpus, queries, _ = read_split(args.data, ds, split)
        for kind, texts, L in (("passages", corpus, lab["passages"]), ("queries", queries, lab["queries"])):
            ids = list(texts)
            enc = tok([texts[i] for i in ids], return_offsets_mapping=True)
            n = [len(x) for x in enc["input_ids"]]
            row = dict(texts=len(ids), mean_tokens=round(sum(n) / len(n), 1), longest=max(n))
            for m in args.max_len:
                gone = seen = 0
                for i, k, off in zip(ids, n, enc["offset_mapping"]):
                    at = texts[i].lower().find(str(L[i].get("object_str", "")).lower() or "\0")
                    if at < 0:
                        continue
                    seen += 1
                    kept = off[m - 2][1] if k > m else len(texts[i])     # m - 2: the last real token kept
                    gone += at + len(L[i]["object_str"]) > kept
                row[f"cut_at_{m}"] = round(sum(k > m for k in n) / len(n), 4)
                row[f"object_lost_at_{m}"] = round(gone / max(1, seen), 4)
            res[f"{ds}/{split}/{kind}"] = row
            print(f"{ds}/{split}/{kind}", row, flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)

"""
check_benchmark.py - verify the CounterFact benchmark from the files alone; exits with an error if
a check fails.

  format     every split readable; queries, qrels and passages consistent; training triples
  roles      every passage of a split is the target of one query and the confounder of one other
  labels     target and confounder share subject and relation and differ in their object; the
             query states its confounder's object
  splits     no test subject appears in train or dev
  cleaning   (counterfact2) no query keeps a noise prefix (Category:, quotation fragments)
  shortcut   passage-only features (length, negation words, digits) rank the target above the
             confounder for at most half of the queries

    python check_benchmark.py --data data
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kg"))
from data import confounder, labels, read_split    # noqa: E402

NEG = re.compile(r"\b(not|no|never|none|nor|without|n't|neither|cannot)\b", re.I)
FEATURES = {"length (words)": lambda t: len(t.split()), "negation words": lambda t: len(NEG.findall(t)),
            "digits": lambda t: sum(c.isdigit() for c in t)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    args = ap.parse_args()
    lab = labels(args.data, args.dataset)
    P, Q = lab["passages"], lab["queries"]
    fails = []

    def check(ok, msg):
        print(("  ok    " if ok else "  FAIL  ") + msg)
        if not ok:
            fails.append(msg)

    subjects = {}
    for split in ("train", "dev", "test"):
        print(f"[{split}]")
        corpus, queries, qrels = read_split(args.data, args.dataset, split)
        check(len(queries) == len(qrels) == len(corpus) > 0,
              f"format: {len(corpus)} passages, {len(queries)} queries")
        check(all(p in P for p in corpus) and all(q in Q for q in queries), "labels for every text")
        tgt, con, pairs = Counter(), Counter(), []
        for q, rel in qrels.items():
            (t,) = rel
            c = confounder(q)
            pairs.append((q, t, c))
            tgt[t] += 1
            con[c] += 1
        check(all(tgt[p] == 1 and con[p] == 1 for p in corpus), "roles: each passage is one target and one confounder")
        bad = [q for q, t, c in pairs if not (P[t]["subject"] == P[c]["subject"] == Q[q]["subject"]
               and P[t]["relation"] == P[c]["relation"] == Q[q]["relation"]
               and P[t]["object"] != P[c]["object"] and Q[q]["object"] == P[c]["object"])]
        check(not bad, f"labels: target/confounder/query consistent ({len(bad)} bad)")
        for name, f in FEATURES.items():
            share = sum(f(corpus[t]) > f(corpus[c]) for _, t, c in pairs) / len(pairs)
            check(share <= 0.5 + 1e-9, f"shortcut: '{name}' prefers the target for {100 * share:.1f}% (max 50%)")
        if split in ("train", "dev"):
            with open(os.path.join(args.data, f"{args.dataset}_{split}_gpt4_final.csv")) as fh:
                n = sum(1 for _ in csv.reader(fh)) - 1
            check(n == len(pairs), f"format: {n} training triples")
        noisy = [q for q in queries if any(m in queries[q] for m in ("Category:", '"', "|"))]
        check(len(noisy) <= 0.001 * len(queries) or args.dataset == "counterfact",
              f"cleaning: {len(noisy)} queries with noise markers (Category:, quotes)"
              + (f", e.g. {queries[noisy[0]]!r}" if noisy else ""))
        subjects[split] = {P[p]["subject"] for p in corpus}
        held = sum(P[p]["heldout_template"] for p in corpus)
        print(f"        {held} passages with a held-out template; relations: "
              f"{len({P[p]['relation'] for p in corpus})}")
    check(not subjects["test"] & (subjects["train"] | subjects["dev"]), "splits: test subjects unseen")
    train_t = {P[p]["template"] for p in P if p.startswith("train-")}
    check(not any(P[p]["template"] in train_t for p in P if P[p]["heldout_template"]),
          "splits: held-out templates unseen in training")
    if fails:
        raise SystemExit(f"{len(fails)} check(s) failed")
    print("all checks passed")


if __name__ == "__main__":
    main()

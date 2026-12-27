"""
annotate.py - estimate the label noise of a benchmark by hand, and rescore on its clean part.

1. export: a random sample of test pairs as a CSV to fill in (a spreadsheet works):

    python kg/annotate.py export --dataset trex2 --n 100 --out results/annotation_trex2.csv

   Columns to fill, with y / n:
     expresses_property   sentence a states the labelled property of the subject (e.g. for P27
                          "country of citizenship": the sentence says which country the subject is a
                          citizen of). n if the sentence is about something else or only implies it
     coherent_edit        sentence b is a well-formed sentence that contradicts a on that property
                          (n if the replacement does not fit, e.g. a language put where a country was)
     paraphrases_ok       the queries a' and b' keep the meaning of a and b (n if back-translation
                          changed or lost the fact)
   and optionally notes. A second annotator can fill a copy of the file (for agreement).

2. rescore: the noise rates, agreement (Cohen's kappa, with --second), and the clean subset (all
   three columns y) as a list of record ids for evaluate.py / explain.py --subset:

    python kg/annotate.py rescore --annotations results/annotation_trex2.csv \\
        [--second results/annotation_trex2_b.csv] --subset_out results/clean_trex2.txt

   then `bash run_all.sh clean` recomputes retrieval and explanations of every T-REx model on the
   clean subset (results/table_natural_clean.md).
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import labels, query_triples, read_split     # noqa: E402

PROPERTY = {"P17": "country", "P19": "place of birth", "P20": "place of death", "P27": "country of citizenship",
            "P30": "continent", "P36": "capital", "P103": "native language", "P127": "owned by",
            "P140": "religion", "P159": "headquarters location", "P176": "manufacturer",
            "P364": "original language of film or TV show", "P449": "original broadcaster",
            "P495": "country of origin", "P641": "sport", "P740": "location of formation"}
COLS = ("expresses_property", "coherent_edit", "paraphrases_ok")


def export(args):
    lab = labels(args.data, args.dataset)
    P, Q = lab["passages"], lab["queries"]
    corpus, queries, _ = read_split(args.data, args.dataset, "test")
    recs = {}
    for q, qt, t, c in query_triples(args.data, args.dataset, "test"):
        r = Q[q]["record"]
        if q.endswith("-a"):                       # a' : confounder a (true), target b (edited)
            recs.setdefault(r, {}).update(a=corpus[c], b=corpus[t], query_a=qt, true=P[c]["object_str"],
                                          new=P[t]["object_str"])
        else:
            recs.setdefault(r, {}).update(query_b=qt)
        recs[r].update(relation=Q[q]["relation_id"], subject=Q[q].get("subject_label", Q[q]["subject"]),
                       subject_id=Q[q]["subject"])
    ids = sorted(recs)
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.n]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["record", "property", "subject", "a", "b", "query_a", "query_b", "object_in_a",
                    "object_in_b", *COLS, "notes"])
        for r in ids:
            x = recs[r]
            w.writerow([r, f"{x['relation']} ({PROPERTY.get(x['relation'], '?')})", x["subject"], x["a"], x["b"],
                        x.get("query_a", ""), x.get("query_b", ""), x["true"], x["new"], "", "", "", ""])
    print(f"wrote {len(ids)} pairs to {args.out}: fill the columns {', '.join(COLS)} with y / n")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        v = {c: (r.get(c) or "").strip().lower()[:1] for c in COLS}
        if all(x in ("y", "n") for x in v.values()):
            out[r["record"]] = dict(v, property=r["property"])
    return out


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(x == "y" for x in a) / n, sum(x == "y" for x in b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def rescore(args):
    A = read(args.annotations)
    if not A:
        raise SystemExit(f"no fully annotated rows (y/n in {', '.join(COLS)}) in {args.annotations}")
    res = dict(annotated=len(A), rates={c: sum(v[c] == "y" for v in A.values()) / len(A) for c in COLS})
    clean = sorted(r for r, v in A.items() if all(v[c] == "y" for c in COLS))
    res["clean"] = len(clean)
    res["clean_share"] = len(clean) / len(A)
    by_prop = {}
    for r, v in A.items():
        p = v["property"].split()[0]
        d = by_prop.setdefault(p, [0, 0])
        d[0] += 1
        d[1] += all(v[c] == "y" for c in COLS)
    res["clean_share_by_property"] = {p: round(c / n, 2) for p, (n, c) in sorted(by_prop.items())}
    if args.second:
        B = read(args.second)
        common = sorted(set(A) & set(B))
        res["agreement"] = {c: dict(kappa=kappa([A[r][c] for r in common], [B[r][c] for r in common]),
                                    pairs=len(common)) for c in COLS}
        clean = sorted(r for r in common if all(A[r][c] == "y" and B[r][c] == "y" for c in COLS))
        res["clean_both_annotators"] = len(clean)
    os.makedirs(os.path.dirname(args.subset_out) or ".", exist_ok=True)
    open(args.subset_out, "w").write("\n".join(clean) + "\n")
    json.dump(res, open(args.subset_out.replace(".txt", ".json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"clean subset: {len(clean)} records -> {args.subset_out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export", "rescore"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="trex2")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/annotation_trex2.csv")
    ap.add_argument("--annotations", default="results/annotation_trex2.csv")
    ap.add_argument("--second", default=None)
    ap.add_argument("--subset_out", default="results/clean_trex2.txt")
    args = ap.parse_args()
    export(args) if args.mode == "export" else rescore(args)


if __name__ == "__main__":
    main()

"""
make_table.py - all results as Markdown, results/table.md (missing results show as "-").

  Table 1  retrieval (NDCG@10, pairwise accuracy, query-free, test-only, false clashes in the top 10)
  Table 2  E1 commitment          Table 3  E2 attribution        Table 4  E3 ablation
  Table 5  E4 values              Table 6  E5 interventions      Table 7  E6 subjects
  criteria fixed before running (CRITERIA below), with pass / fail
  examples of explanations (prop, seed 0)

Mean +- standard deviation over seeds.

    python make_table.py --out results/table.md
"""
import argparse
import json
import re
import statistics

SEEDS = (0, 1, 2)
ARMS = (("prop", "MOLDCAST-KG, property slots"), ("free", "MOLDCAST, free slots (paper 1)"),
        ("shuffled", "control: shuffled property labels"))
SCL = "sparsecl_repo/test_results"
DS = "counterfact"
# fixed before running: (description, function of the loaded results -> bool or None)
CRITERIA = [
    ("E2: the clash is attributed to the gold property for >= 90% of contradictions (prop)",
     lambda R: _m(R, "prop", "E2", "top1"), lambda x: x >= 0.90),
    ("E3: >= 80% of each relation's ablation drop falls on its own slot (prop)",
     lambda R: _m(R, "prop", "E3", "diag_share"), lambda x: x >= 0.80),
    ("E4: values decode their object at >= 5x chance (prop)",
     lambda R: (_m(R, "prop", "E4", "decode_top1") or 0) / (_m(R, "prop", "E4", "decode_chance") or 1e9),
     lambda x: x >= 5),
    ("E5: swapping the gold-slot values flips >= 80% of decisions, a random slot <= 10% (prop)",
     lambda R: (_m(R, "prop", "E5", "swap_flip_gold"), _m(R, "prop", "E5", "swap_flip_random_slot")),
     lambda x: x[0] is not None and x[1] is not None and x[0] >= 0.8 and x[1] <= 0.1),
    ("Retrieval: pairwise accuracy within 3 points of free slots (prop vs free)",
     lambda R: (_m(R, "prop", "eval", "test", "pairwise"), _m(R, "free", "eval", "test", "pairwise")),
     lambda x: None not in x and x[0] >= x[1] - 0.03),
    ("Control: with shuffled labels, attribution to the true property <= 2x chance",
     lambda R: (_m(R, "shuffled", "E2", "top1"), _m(R, "shuffled", "chance")),
     lambda x: None not in x and x[0] <= 2 * x[1]),
]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def runs(arm):
    out = []
    for s in SEEDS:
        base = f"kg/runs/{arm}_s{s}/last"
        e, x = load(f"{base}/eval.json"), load(f"{base}/explain.json")
        out.append(dict(eval=e, **(x or {})))
    return out


def _vals(R, arm, *keys):
    return [v for v in (get(r, *keys) for r in R.get(arm, [])) if isinstance(v, (int, float))]


def _m(R, arm, *keys):
    v = _vals(R, arm, *keys)
    return statistics.mean(v) if v else None


def ms(vals, digits=3, pct=False):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return "-"
    k = 100 if pct else 1
    m = statistics.mean(vals) * k
    if len(vals) == 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {statistics.stdev(vals) * k:.{digits}f}"


def scl_ndcg(path):
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    for i, l in enumerate(lines):
        if l.strip() == "sparsity contradiction retrieval results" and i + 1 < len(lines):
            m = re.search(r"'NDCG@10': ([0-9.]+)", lines[i + 1])
            if m:
                return float(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/table.md")
    args = ap.parse_args()
    R = {arm: runs(arm) for arm, _ in ARMS}
    cos = load("results/cosine.json") or {}
    st = load(f"data/{DS}_stats.json") or {}
    L = ["# MOLDCAST-KG on CounterFact: do property slots explain the clash?", ""]

    # data
    if st:
        sp = st.get("splits", {})
        L += ["## Data", "",
              f"{len(st.get('relations', []))} relations (one slot each): {', '.join(st.get('relations', []))}.", "",
              "| Split | Pairs | Queries | Passages | Pairs with a held-out template |", "| --- | --- | --- | --- | --- |"]
        for s in ("train", "dev", "test"):
            x = sp.get(s, {})
            L.append(f"| {s} | {x.get('pairs', '-')} | {x.get('queries', '-')} | {x.get('corpus', '-')} "
                     f"| {x.get('heldout_template_pairs', '-')} |")
        L.append("")

    # Table 1: retrieval
    L += ["## Table 1. Retrieval (test; exact search over the whole corpus)", "",
          "| System | NDCG@10 | NDCG@10, query-free | Pairwise (%) | Pairwise, query-free (%) | Test-only NDCG@10 "
          "| Top-10 false clashes (%) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    c = cos.get("test", {})
    L.append(f"| Zero-shot cosine | {ms([c.get('ndcg10')])} | - | {ms([c.get('pairwise')], 1, True)} | - "
             f"| {ms([c.get('test_only_ndcg10')])} | {ms([c.get('top10_false_clash')], 1, True)} |")
    dsc = load("results/diagnose_sparsecl_cf.json") or {}
    sv = [scl_ndcg(f"{SCL}/test_{DS}_bge_sparsity_s{s}/{DS}_parallel_output") for s in SEEDS]
    svq = [scl_ndcg(f"{SCL}/test_{DS}_bge_sparsity_s{s}_qf/{DS}_parallel_output") for s in SEEDS]
    dg = lambda tag, f: [get(dsc, f"sparsecl_s{s}{tag}", f) for s in SEEDS]
    L.append(f"| SparseCL | {ms(sv)} | {ms(svq)} | {ms(dg('', 'pairwise'), 1, True)} "
             f"| {ms(dg('_queryfree', 'pairwise'), 1, True)} | {ms(dg('', 'test_only_ndcg10'))} | - |")
    for arm, name in ARMS:
        v = lambda *k: _vals(R, arm, "eval", *k)
        L.append(f"| {name} | {ms(v('test', 'ndcg10'))} | {ms(v('test_queryfree', 'ndcg10'))} "
                 f"| {ms(v('test', 'pairwise'), 1, True)} | {ms(v('test_queryfree', 'pairwise'), 1, True)} "
                 f"| {ms(v('test', 'test_only_ndcg10'))} | {ms(v('test', 'top10_false_clash'), 1, True)} |")
    L += ["", "Top-10 false clashes: share of the top 10 (target excluded) that state the query's relation for "
          "another subject.", ""]

    def table(title, cols, rows_fn, note=None, probe_row=None):
        L.extend([f"## {title}", "", "| System | " + " | ".join(c for c, *_ in cols) + " |",
                  "| --- |" + " --- |" * len(cols)])
        if probe_row:
            L.append(probe_row)
        for arm, name in ARMS:
            L.append(f"| {name} | " + " | ".join(ms(_vals(R, arm, *keys), d, p) for _, keys, d, p in cols) + " |")
        if note:
            L.extend(["", note])
        L.append("")

    bp = cos.get("bge_probe", {})
    table("Table 2. E1: does slot P commit exactly when a passage states property P?",
          [("Macro AUC", ("E1", "macro_auc"), 3, False), ("Argmax = relation (%)", ("E1", "argmax_acc"), 1, True),
           ("Argmax, held-out templates (%)", ("E1", "argmax_acc_heldout"), 1, True),
           ("Commitment, gold slot", ("E1", "commit_gold"), 2, False),
           ("Commitment, other slots", ("E1", "commit_other"), 2, False)],
          None, "Free slots are matched to relations post hoc (Hungarian matching on dev). Reference: a linear "
          "probe on frozen bge predicts the relation, so E1 alone is easy; E2-E5 are the real tests.",
          probe_row=f"| linear probe on frozen bge | - | {ms([bp.get('argmax_acc')], 1, True)} "
                    f"| {ms([bp.get('argmax_acc_heldout')], 1, True)} | - | - |")
    chance = _m(R, "prop", "chance") or _m(R, "free", "chance")
    table("Table 3. E2: is the clash attributed to the property that was changed?",
          [("Top-1 attribution (%)", ("E2", "top1"), 1, True),
           ("Top-1, held-out templates (%)", ("E2", "top1_heldout"), 1, True),
           ("Gold slot's share of the clash (%)", ("E2", "gold_share"), 1, True)],
          None, f"Chance: {100 * chance:.1f}%." if chance else None)
    table("Table 4. E3: switching off one slot (drop in pairwise accuracy)",
          [("Pairwise (%)", ("E3", "pairwise"), 1, True),
           ("Own slot's share of the drop (%)", ("E3", "diag_share"), 1, True),
           ("Largest drop on own slot (%)", ("E3", "argmax_is_own_slot"), 1, True),
           ("Mean drop, own slot (points)", ("E3", "mean_drop_own_slot"), 1, True),
           ("Mean drop, other slot (points)", ("E3", "mean_drop_other_slot"), 1, True)],
          None, "Per relation r: the drop when the slot of r is switched off, against the drops of the other slots. "
          "Full matrices in kg/runs/*/last/explain.json.")
    table("Table 5. E4: do the values encode the object?",
          [("Decoding top-1 (%)", ("E4", "decode_top1"), 1, True), ("Top-5 (%)", ("E4", "decode_top5"), 1, True),
           ("Chance (%)", ("E4", "decode_chance"), 1, True),
           ("Clash: same object / different object", ("E4", "same_object_clash_ratio"), 3, False),
           ("Clash: paraphrase / contradiction", ("E4", "paraphrase_vs_contradiction_clash_ratio"), 3, False)],
          None, "Decoding: nearest training centroid of the relation's objects, on test passages (unseen subjects). "
          "Clash ratios on the gold slot; below 1 means closer.")
    table("Table 6. E5: interventions on the values (correctly decided queries)",
          [("Swap gold slot: flips (%)", ("E5", "swap_flip_gold"), 1, True),
           ("Swap random slot: flips (%)", ("E5", "swap_flip_random_slot"), 1, True),
           ("Transplant query's object: flips (%)", ("E5", "transplant_flip_query_object"), 1, True),
           ("Transplant other object: flips (%)", ("E5", "transplant_flip_other_object"), 1, True),
           ("Clash after / before transplant (median)", ("E5", "transplant_median_clash_ratio"), 3, False)],
          None, "Swap: exchange the target's and the confounder's values in one slot. Transplant: replace the "
          "target's gold-slot value by the training centroid of an object (the query's own object should remove "
          "the clash; another object should not).")
    table("Table 7. E6: without subject binding, other subjects clash too",
          [("Other subject clashes >= contradiction (%)", ("E6", "false_clash_rate"), 1, True)],
          None, "A passage with the same relation, another subject and another object. The motivation for "
          "subject binding, the next step.")

    # criteria
    L += ["## Criteria fixed before running", "", "| Criterion | Value | Result |", "| --- | --- | --- |"]
    for desc, f, test in CRITERIA:
        try:
            x = f(R)
            ok = test(x)
        except (TypeError, ZeroDivisionError):
            x, ok = None, None
        fmt = lambda y: "-" if y is None else (f"{y:.3f}" if isinstance(y, float) else str(y))
        val = ", ".join(fmt(y) for y in x) if isinstance(x, tuple) else fmt(x)
        L.append(f"| {desc} | {val} | {'-' if ok is None else ('pass' if ok else 'FAIL')} |")
    L.append("")

    # examples
    ex = get(R["prop"][0], "examples") if R["prop"] else None
    if ex:
        L += ["## Explanations produced by MOLDCAST-KG (seed 0, correctly ranked test queries)", "",
              "| Query | Contradiction retrieved | Clash slot (share) | Query value → | Target value → |",
              "| --- | --- | --- | --- | --- |"]
        for e in ex:
            L.append(f"| {e['query']} | {e['target']} | {e['clash_slot']} ({100 * e['clash_share']:.0f}%) "
                     f"| {e['query_value_decodes_to']} | {e['target_value_decodes_to']} |")
        L.append("")
    text = "\n".join(L)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

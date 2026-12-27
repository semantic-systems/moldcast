"""
make_table_cf2.py - round 2 as Markdown, results/table_cf2.md (missing results show as "-").

  Table 1  retrieval: normal, query-free, hard (most committed slot only), oracle (gold slot only)
  Table 2  E1 commitment     Table 3  E2 attribution     Table 4  E3 ablation
  Table 5  E4 values         Table 6  E5 interventions   Table 7  E6 subjects
  Table 8  by object type (places, languages, organisations, other) and the hub slots
  Table 9  round-1 models: hard and oracle diagnostics on the round-1 benchmark
  criteria: the six criteria of round 1, unchanged, for every property arm against its control
  examples of explanations (best property arm, seed 0)

Mean +- standard deviation over seeds.

    python make_table_cf2.py --out results/table_cf2.md
"""
import argparse
import os
import statistics

from make_table import get, load, ms, scl_ndcg

SEEDS = (0, 1, 2)
DS = "counterfact2"
RUNS = "kg/runs_cf2"
SCL = "sparsecl_repo/test_results"
ARMS = (("prop", "property slots, round 1 (sigmoid)"),
        ("sd", "property slots, softmax + detached + bounded"),
        ("routed", "property slots, gold-routed training"),
        ("free", "free slots (paper 1)"),
        ("shuffled_sd", "control for sd: shuffled labels"),
        ("shuffled_routed", "control for routed: shuffled labels"),
        ("sd_bound", "sd + subject binding"),
        ("routed_bound", "routed + subject binding"),
        ("shuffled_sd_bound", "control for sd + binding: shuffled labels"),
        ("shuffled_routed_bound", "control for routed + binding: shuffled labels"))
CONTROL = {"prop": "shuffled_sd", "sd": "shuffled_sd", "routed": "shuffled_routed",
           "sd_bound": "shuffled_sd_bound", "routed_bound": "shuffled_routed_bound"}
GROUPS = ("place", "language", "organisation", "other")


def runs(arm):
    out = []
    for s in SEEDS:
        base = f"{RUNS}/{arm}_s{s}/last"
        e, x = load(f"{base}/eval.json"), load(f"{base}/explain.json")
        out.append(dict(eval=e, sweep=load(f"{base}/alpha_sweep.json"), **(x or {})))
    return out


def vals(R, arm, *keys):
    return [v for v in (get(r, *keys) for r in R.get(arm, [])) if isinstance(v, (int, float))]


def mean(R, arm, *keys):
    v = vals(R, arm, *keys)
    return statistics.mean(v) if v else None


def criteria(R, arm):
    """the six criteria of round 1, unchanged (thresholds fixed before round 1)."""
    m = lambda *k: mean(R, arm, *k)
    c = CONTROL[arm]
    dec, ch = m("E4", "decode_top1"), m("E4", "decode_chance")
    pa, pf = m("eval", "test", "pairwise"), mean(R, "free", "eval", "test", "pairwise")
    sg, sr = m("E5", "swap_flip_gold"), m("E5", "swap_flip_random_slot")
    ct, cc = mean(R, c, "E2", "top1"), mean(R, c, "chance")
    t = lambda x, f: None if x is None else f(x)
    return [
        ("E2 attribution >= 90%", m("E2", "top1"), t(m("E2", "top1"), lambda x: x >= 0.9)),
        ("E3 own slot's share of the drop >= 80%", m("E3", "diag_share"), t(m("E3", "diag_share"), lambda x: x >= 0.8)),
        ("E4 decoding >= 5x chance", dec / ch if dec and ch else None, dec / ch >= 5 if dec and ch else None),
        ("E5 swap flips >= 80%, random slot <= 10%", sg, None if None in (sg, sr) else sg >= 0.8 and sr <= 0.1),
        ("pairwise within 3 points of free slots", pa, None if None in (pa, pf) else pa >= pf - 0.03),
        ("its shuffled-label control: attribution <= 2x chance", ct, None if None in (ct, cc) else ct <= 2 * cc),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/table_cf2.md")
    args = ap.parse_args()
    R = {arm: runs(arm) for arm, _ in ARMS}
    cos = load("results/cosine_cf2.json") or {}
    st = load(f"data/{DS}_stats.json") or {}
    L = ["# Round 2: MOLDCAST-KG on CounterFact (functional relations, cleaned queries)", ""]
    if st:
        sp, groups = st.get("splits", {}), st.get("groups", {})
        L += ["## Data", "",
              f"{len(st.get('relations', []))} relations (one slot each): "
              + ", ".join(f"{p} ({groups.get(p, '?')})" for p in st.get("relations", [])) + ".", "",
              "| Split | Pairs | Queries | Passages | Pairs with a held-out template |", "| --- | --- | --- | --- | --- |"]
        for s in ("train", "dev", "test"):
            x = sp.get(s, {})
            L.append(f"| {s} | {x.get('pairs', '-')} | {x.get('queries', '-')} | {x.get('corpus', '-')} "
                     f"| {x.get('heldout_template_pairs', '-')} |")
        L.append("")

    # Table 1
    L += ["## Table 1. Retrieval (test; exact search over the whole corpus)", "",
          "| System | NDCG@10 | Pairwise (%) | Query-free pairwise (%) | Test-only NDCG@10 | Hard: NDCG@10 / pairwise (%) "
          "| Oracle: NDCG@10 / pairwise (%) | Top-10 false clashes (%) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    c = cos.get("test", {})
    L.append(f"| Zero-shot cosine | {ms([c.get('ndcg10')])} | {ms([c.get('pairwise')], 1, True)} | - "
             f"| {ms([c.get('test_only_ndcg10')])} | - | - | {ms([c.get('top10_false_clash')], 1, True)} |")
    dsc = load("results/diagnose_sparsecl_cf2.json") or {}
    sv = [scl_ndcg(f"{SCL}/test_{DS}_bge_sparsity_s{s}/{DS}_parallel_output") for s in SEEDS]
    dg = lambda tag, f: [get(dsc, f"sparsecl_s{s}{tag}", f) for s in SEEDS]
    L.append(f"| SparseCL | {ms(sv)} | {ms(dg('', 'pairwise'), 1, True)} | {ms(dg('_queryfree', 'pairwise'), 1, True)} "
             f"| {ms(dg('', 'test_only_ndcg10'))} | - | - | - |")
    for arm, name in ARMS:
        v = lambda *k: vals(R, arm, "eval", *k)
        L.append(f"| {name} | {ms(v('test', 'ndcg10'))} | {ms(v('test', 'pairwise'), 1, True)} "
                 f"| {ms(v('test_queryfree', 'pairwise'), 1, True)} | {ms(v('test', 'test_only_ndcg10'))} "
                 f"| {ms(v('test_hard', 'ndcg10'))} / {ms(v('test_hard', 'pairwise'), 1, True)} "
                 f"| {ms(v('test_oracle', 'ndcg10'))} / {ms(v('test_oracle', 'pairwise'), 1, True)} "
                 f"| {ms(v('test', 'top10_false_clash'), 1, True)} |")
    L += ["", "Hard: every text uses only its most committed slot. Oracle: every text uses only the slot of its "
          "gold relation (property-supervised models). Each with its own alpha, chosen on dev.", ""]

    def table(title, cols, note=None, extra_rows=()):
        L.extend([f"## {title}", "", "| System | " + " | ".join(col for col, *_ in cols) + " |",
                  "| --- |" + " --- |" * len(cols)])
        L.extend(extra_rows)
        for arm, name in ARMS:
            L.append(f"| {name} | " + " | ".join(ms(vals(R, arm, *k), d, p) for _, k, d, p in cols) + " |")
        if note:
            L.extend(["", note])
        L.append("")

    bp = cos.get("bge_probe", {})
    table("Table 2. E1: does slot P commit exactly when a passage states P?",
          [("Macro AUC", ("E1", "macro_auc"), 3, False), ("Argmax = relation (%)", ("E1", "argmax_acc"), 1, True),
           ("Argmax, held-out templates (%)", ("E1", "argmax_acc_heldout"), 1, True),
           ("Commitment, gold slot", ("E1", "commit_gold"), 2, False),
           ("Commitment, other slots", ("E1", "commit_other"), 2, False)],
          "Free slots matched to relations post hoc (Hungarian, dev).",
          [f"| linear probe on frozen bge | - | {ms([bp.get('argmax_acc')], 1, True)} "
           f"| {ms([bp.get('argmax_acc_heldout')], 1, True)} | - | - |"])
    ch = mean(R, "sd", "chance") or mean(R, "prop", "chance")
    table("Table 3. E2: is the clash attributed to the property that changed?",
          [("Top-1 (%)", ("E2", "top1"), 1, True), ("Top-1, held-out templates (%)", ("E2", "top1_heldout"), 1, True),
           ("Gold slot's share (%)", ("E2", "gold_share"), 1, True),
           ("Misattributions to the top-2 wrong slots (%)", ("hubs", "top2_share"), 1, True)],
          f"Chance: {100 * ch:.1f}%." if ch else None)
    table("Table 4. E3: switching off one slot",
          [("Pairwise (%)", ("E3", "pairwise"), 1, True), ("Own slot's share of the drop (%)", ("E3", "diag_share"), 1, True),
           ("Largest drop on own slot (%)", ("E3", "argmax_is_own_slot"), 1, True),
           ("Mean drop, own slot (points)", ("E3", "mean_drop_own_slot"), 1, True),
           ("Mean drop, other slot (points)", ("E3", "mean_drop_other_slot"), 1, True)])
    table("Table 5. E4: do the values encode the object?",
          [("Decoding top-1 (%)", ("E4", "decode_top1"), 1, True), ("Chance (%)", ("E4", "decode_chance"), 1, True),
           ("Clash: same / different object", ("E4", "same_object_clash_ratio"), 3, False),
           ("Clash: paraphrase / contradiction", ("E4", "paraphrase_vs_contradiction_clash_ratio"), 3, False)])
    table("Table 6. E5: interventions on the values",
          [("Swap gold slot: flips (%)", ("E5", "swap_flip_gold"), 1, True),
           ("Swap random slot: flips (%)", ("E5", "swap_flip_random_slot"), 1, True),
           ("Transplant query's object: flips (%)", ("E5", "transplant_flip_query_object"), 1, True),
           ("Transplant other object: flips (%)", ("E5", "transplant_flip_other_object"), 1, True),
           ("Other object: clash after / before (median)", ("E5", "transplant_other_median_clash_ratio"), 2, False)])
    table("Table 6b. E5 at the alpha that maximises dev pairwise accuracy (from the alpha sweep)",
          [("Pairwise (%)", ("E5_high_alpha", "pairwise"), 1, True),
           ("Swap gold slot: flips (%)", ("E5_high_alpha", "swap_flip_gold"), 1, True),
           ("Swap random slot: flips (%)", ("E5_high_alpha", "swap_flip_random_slot"), 1, True),
           ("Transplant query's object: flips (%)", ("E5_high_alpha", "transplant_flip_query_object"), 1, True),
           ("Transplant other object: flips (%)", ("E5_high_alpha", "transplant_flip_other_object"), 1, True)])
    table("Table 10. Alpha sweep (test): at the paper's alpha (best dev NDCG) and at the best dev-pairwise alpha",
          [("NDCG@10", ("sweep", "at_dev_ndcg", "ndcg10"), 3, False),
           ("Pairwise (%)", ("sweep", "at_dev_ndcg", "pairwise"), 1, True),
           ("Top-10 false clashes (%)", ("sweep", "at_dev_ndcg", "top10_false_clash"), 1, True),
           ("NDCG@10 at high α", ("sweep", "at_dev_pairwise", "ndcg10"), 3, False),
           ("Pairwise at high α (%)", ("sweep", "at_dev_pairwise", "pairwise"), 1, True),
           ("Top-10 false clashes at high α (%)", ("sweep", "at_dev_pairwise", "top10_false_clash"), 1, True)])
    table("Table 7. E6: other subjects (no subject binding yet)",
          [("Other subject clashes >= contradiction (%)", ("E6", "false_clash_rate"), 1, True)])

    # Table 8: by object type
    L += ["## Table 8. By object type (round 1: hub slots took over places and languages)", "",
          "| System | Group | Queries | E2 top-1 (%) | Gold slot's share (%) | E3 own share (%) | E5 swap flips (%) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, name in ARMS:
        if arm == "free":
            continue
        for g in GROUPS:
            q = vals(R, arm, "groups", g, "queries")
            if not q:
                continue
            gv = lambda k: vals(R, arm, "groups", g, k)
            L.append(f"| {name} | {g} | {int(statistics.mean(q))} | {ms(gv('E2_top1'), 1, True)} "
                     f"| {ms(gv('E2_gold_share'), 1, True)} | {ms(gv('E3_diag_share'), 1, True)} "
                     f"| {ms(gv('E5_swap_flip_gold'), 1, True)} |")
    hubs = [(name, get(R[arm][0], "hubs", "top_slots")) for arm, name in ARMS if R[arm] and get(R[arm][0], "hubs")]
    if hubs:
        L += ["", "Slots that absorb most misattributed clashes (seed 0): " + "; ".join(
            f"{name}: " + ", ".join(f"{h['slot']} {100 * h['share']:.0f}%" for h in hs) for name, hs in hubs if hs) + "."]
    L.append("")

    # Table 9: round-1 models
    d1 = [load(f"kg/runs/prop_s{s}/last/eval_diag.json") or {} for s in SEEDS]
    e1 = [load(f"kg/runs/prop_s{s}/last/eval.json") or {} for s in SEEDS]
    if any(d1):
        g = lambda D, *k: [get(x, *k) for x in D]
        L += ["## Table 9. Round-1 property model on the round-1 benchmark: all slots, hard, gold slot only", "",
              "| Scoring | NDCG@10 | Pairwise (%) |", "| --- | --- | --- |",
              f"| all slots (round 1) | {ms(g(e1, 'test', 'ndcg10'))} | {ms(g(e1, 'test', 'pairwise'), 1, True)} |",
              f"| most committed slot only | {ms(g(d1, 'test_hard', 'ndcg10'))} | {ms(g(d1, 'test_hard', 'pairwise'), 1, True)} |",
              f"| gold relation's slot only (oracle) | {ms(g(d1, 'test_oracle', 'ndcg10'))} "
              f"| {ms(g(d1, 'test_oracle', 'pairwise'), 1, True)} |", ""]

    # criteria
    L += ["## Criteria fixed before round 1 (unchanged)", "",
          "| Criterion | " + " | ".join(name for arm, name in ARMS if arm in CONTROL) + " |",
          "| --- |" + " --- |" * len(CONTROL)]
    crit = {arm: criteria(R, arm) for arm in CONTROL}
    fmt = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    for i in range(6):
        cells = []
        for arm, _ in ARMS:
            if arm not in CONTROL:
                continue
            _, val, ok = crit[arm][i]
            cells.append(f"{fmt(val)} ({'-' if ok is None else ('pass' if ok else 'FAIL')})")
        L.append(f"| {crit['sd'][i][0]} | " + " | ".join(cells) + " |")
    L.append("")

    # examples from the best property arm (by E2)
    best = max(CONTROL, key=lambda a: mean(R, a, "E2", "top1") or -1)
    ex = get(R[best][0], "examples") if R[best] else None
    if ex:
        L += [f"## Explanations ({dict(ARMS)[best]}, seed 0)", "",
              "| Query | Contradiction retrieved | Gold | Clash slot (share) | Query value → | Target value → |",
              "| --- | --- | --- | --- | --- | --- |"]
        for e in ex:
            L.append(f"| {e['query']} | {e['target']} | {e['gold_relation']} | {e['clash_slot']} "
                     f"({100 * e['clash_share']:.0f}%) | {e['query_value_decodes_to']} | {e['target_value_decodes_to']} |")
        L.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

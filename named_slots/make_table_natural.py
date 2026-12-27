"""
make_table_natural.py - results on the natural-text benchmark (T-REx sentences), results/table_natural.md.

Two settings for every model:
  zero-shot   trained on CounterFact (kg/runs_cf2), evaluated on T-REx (files *_trex2.json)
  in-domain   trained on T-REx's training split (kg/runs_trex2)
alpha is always chosen on T-REx's development split. Entity binding uses the Wikidata identifiers of
the subjects (from T-REx's alignment, not from string matching).

    python make_table_natural.py --out results/table_natural.md
"""
import argparse
import os
import statistics

from make_table import get, load, ms

SEEDS = (0, 1, 2)
ARMS = (("prop", "property slots, sigmoid"), ("sd", "property slots, softmax + detached + bounded"),
        ("routed", "property slots, gold-routed"), ("free", "free slots"),
        ("shuffled_sd", "control for sd: shuffled labels"), ("shuffled_routed", "control for routed: shuffled labels"))



def runs(base, arm, tag):
    out = []
    for s in SEEDS:
        d = f"{base}/{arm}_s{s}/last"
        e = load(f"{d}/eval{tag}.json")
        if e is None:
            continue
        out.append(dict(eval=e, gate=load(f"{d}/entity_gate{tag}.json"), **(load(f"{d}/explain{tag}.json") or {})))
    return out


def vals(rs, *k):
    return [v for v in (get(r, *k) for r in rs) if isinstance(v, (int, float))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="trex2")
    ap.add_argument("--variant", default="", help="'clean': results on the annotated clean subset")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    DS, v = args.dataset, ("_" + args.variant if args.variant else "")
    SETTINGS = (("zero-shot", "kg/runs_cf2", f"_{DS}{v}"), ("in-domain", f"kg/runs_{DS}", v))
    args.out = args.out or f"results/table_natural_{DS}{v}.md"
    R = {(st, arm): runs(base, arm, tag) for st, base, tag in SETTINGS for arm, _ in ARMS}
    st = load(f"data/{DS}_stats.json") or {}
    L = [f"# Natural text: T-REx sentences ({DS}{', clean subset' if v else ''})", ""]
    ann = load(f"results/clean_{DS}.json")
    if ann:
        L += [f"Annotation: {ann['annotated']} pairs; the sentence states the property: "
              f"{100 * ann['rates']['expresses_property']:.0f}%; the edit is coherent: "
              f"{100 * ann['rates']['coherent_edit']:.0f}%; the paraphrases keep the facts: "
              f"{100 * ann['rates']['paraphrases_ok']:.0f}%; clean (all three): {ann['clean']} "
              f"({100 * ann['clean_share']:.0f}%)."
              + (" Agreement (kappa): " + ", ".join(f"{c} {x['kappa']:.2f}" for c, x in ann["agreement"].items()
                                                     if x["kappa"] is not None) if ann.get("agreement") else ""), ""]
    if st:
        L += ["| Split | Pairs | Queries | Mean words per sentence | Subject named differently from its label |",
              "| --- | --- | --- | --- | --- |"]
        for s in ("train", "dev", "test"):
            x = st.get("splits", {}).get(s, {})
            L.append(f"| {s} | {x.get('pairs', '-')} | {x.get('queries', '-')} | {x.get('mean_words', '-')} "
                     f"| {ms([x.get('subject_name_differs_from_label')], 1, True)} |")
        L += ["", "Relations: " + ", ".join(f"{p} ({c})" for p, c in st.get("relation_counts", {}).items() if c), ""]

    # retrieval
    cos = load(f"results/entity_gate_cosine_{DS}.json") or {}
    cz = load(f"results/cosine_{DS}.json") or {}
    L += ["## Retrieval (test; alpha chosen on T-REx dev)", "",
          "| System | Setting | NDCG@10 | Pairwise (%) | Query-free pairwise (%) | Top-10 false clashes (%) "
          "| Entity binding: NDCG@10 | Entity binding: pairwise (%) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    c, cf = cos.get("cosine", cz.get("test", {})), cos.get("cosine_subject_filter", {})
    L.append(f"| zero-shot cosine | - | {ms([c.get('ndcg10')])} | {ms([c.get('pairwise')], 1, True)} | - "
             f"| {ms([c.get('top10_false_clash')], 1, True)} | {ms([cf.get('ndcg10')])} | {ms([cf.get('pairwise')], 1, True)} |")
    for arm, name in ARMS:
        for setting, _, _ in SETTINGS:
            rs = R[(setting, arm)]
            if not rs:
                continue
            v = lambda *k: vals(rs, *k)
            L.append(f"| {name} | {setting} | {ms(v('eval', 'test', 'ndcg10'))} | {ms(v('eval', 'test', 'pairwise'), 1, True)} "
                     f"| {ms(v('eval', 'test_queryfree', 'pairwise'), 1, True)} | {ms(v('eval', 'test', 'top10_false_clash'), 1, True)} "
                     f"| {ms(v('gate', 'gates', 'oracle', 'at_dev_ndcg', 'ndcg10'))} "
                     f"| {ms(v('gate', 'gates', 'oracle', 'at_dev_ndcg', 'pairwise'), 1, True)} |")
    L += ["", "Entity binding: the clash only between texts about the same Wikidata subject.", ""]

    # explanations
    bp = cz.get("bge_probe", {})
    L += ["## Explanations (test)", "",
          "| System | Setting | E1 argmax = relation (%) | E2 top-1 (%) | E2 gold share (%) | E3 own share (%) "
          "| E4 decoding (%) | E4 chance (%) | E5 swap gold / random (%) | E5 at high α: gold / random (%) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
          f"| linear probe on frozen bge | - | {ms([bp.get('argmax_acc')], 1, True)} | - | - | - | - | - | - | - |"]
    for arm, name in ARMS:
        for setting, _, _ in SETTINGS:
            rs = R[(setting, arm)]
            if not rs:
                continue
            v = lambda *k: vals(rs, *k)
            L.append(f"| {name} | {setting} | {ms(v('E1', 'argmax_acc'), 1, True)} | {ms(v('E2', 'top1'), 1, True)} "
                     f"| {ms(v('E2', 'gold_share'), 1, True)} | {ms(v('E3', 'diag_share'), 1, True)} "
                     f"| {ms(v('E4', 'decode_top1'), 1, True)} | {ms(v('E4', 'decode_chance'), 1, True)} "
                     f"| {ms(v('E5', 'swap_flip_gold'), 1, True)} / {ms(v('E5', 'swap_flip_random_slot'), 1, True)} "
                     f"| {ms(v('E5_high_alpha', 'swap_flip_gold'), 1, True)} / {ms(v('E5_high_alpha', 'swap_flip_random_slot'), 1, True)} |")
    L += ["", "E4 decoding: centroids from T-REx training passages (also for zero-shot models).", ""]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

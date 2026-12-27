"""
make_table_acl.py - results/table_acl.md: the additional experiments of run_acl.sh. Every table can be
built while other jobs are still running; missing results are shown as "-".

    python make_table_acl.py --out results/table_acl.md
"""
import argparse
import os

from make_table import get, load, ms

SEEDS = (0, 1, 2)
GATES = (("none", "no binding"), ("linked_soft", "linker, all entities (primary)"), ("linked_any", "linker, any shared entity"),
         ("linked_first", "linker, first entity"), ("linked_subject", "linker, gold choice of subject (diagnostic)"),
         ("oracle", "gold subject"))
NAMES = dict(free="free slots", sd="Slotify SD", routed="Slotify R", shuffled_sd="shuffled control (SD)",
             prop="Slotify sigma (all three removed)", abl_sigmoid="SD, independent (sigmoid) commitments",
             abl_joint="SD, clash trains the commitments", abl_unbounded="SD, unbounded values")


def seeds(pattern):
    return [x for x in (load(pattern.format(s=s)) for s in SEEDS) if x]


def cell(rs, *keys, d=1, pct=True):
    return ms([v for v in (get(r, *keys) for r in rs) if isinstance(v, (int, float))], d, pct)


def gate_table(rows, gates):
    L = ["| System | Seeds | " + " | ".join(f"{n}: NDCG@10 / pairwise (%)" for _, n in gates) + " |",
         "| --- " * (len(gates) + 2) + "|"]
    for name, rs in rows:
        if rs:
            L.append(f"| {name} | {len(rs)} | " + " | ".join(
                cell(rs, "gates", g, "at_dev_ndcg", "ndcg10", d=3, pct=False) + " / "
                + cell(rs, "gates", g, "at_dev_ndcg", "pairwise") for g, _ in gates) + " |")
    return L + [""]


def explain_table(rows):
    L = ["| System | Seeds | Pairwise, no binding (%) | Pairwise, gold binding (%) | E1 argmax (%) | E2 top-1 (%) | E2 gold share (%) "
         "| E3 own share (%) | E4 decoding (%) | E5 swap gold / random (%) |", "| --- " * 10 + "|"]
    for name, base in rows:
        ev, ex = seeds(base + "/eval.json"), seeds(base + "/explain.json")
        ga = seeds(base + "/linked_gate.json") or seeds(base + "/entity_gate.json")
        if ev or ex:
            L.append(f"| {name} | {max(len(ev), len(ex))} | {cell(ev, 'test', 'pairwise')} "
                     f"| {cell(ga, 'gates', 'oracle', 'at_dev_ndcg', 'pairwise')} | {cell(ex, 'E1', 'argmax_acc')} "
                     f"| {cell(ex, 'E2', 'top1')} | {cell(ex, 'E2', 'gold_share')} | {cell(ex, 'E3', 'diag_share')} "
                     f"| {cell(ex, 'E4', 'decode_top1')} | {cell(ex, 'E5', 'swap_flip_gold')} / {cell(ex, 'E5', 'swap_flip_random_slot')} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/table_acl.md")
    args = ap.parse_args()
    L = ["# Additional experiments for the ACL submission", "",
         "Test splits; mean ± standard deviation over seeds; alpha chosen on dev for every system and gate.", ""]

    st = load("results/linker_stats_trex2.json") or {}
    L += ["## 1. The entity linker on T-REx", "", f"{st.get('meta', '(not run yet)')}", ""]
    if st:
        L += ["| Measure | dev | test |", "| --- | --- | --- |"]
        for k in st["test"]:
            share = k not in ("queries", "entities_per_query", "other_passages_sharing_an_entity")
            f = lambda x: f"{100 * x:.1f}%" if share else f"{x:.1f}" if isinstance(x, float) else str(x)
            L.append(f"| {k.replace('_', ' ')} | {f(st['dev'][k])} | {f(st['test'][k])} |")
        L.append("")

    L += ["## 2. T-REx retrieval: predicted against gold entities", ""]
    rows = [("cosine", [x for x in [load("results/linked_gate_trex2_cosine.json")] if x]),
            ("SparseCL", seeds("results/linked_gate_trex2_sparsecl_s{s}.json"))]
    for base, tag, what in (("kg/runs_trex2", "", "trained on T-REx"), ("kg/runs_cf2", "_trex2", "trained on CounterFact"),
                            ("kg/runs_trex2_len128", "", "trained on T-REx, 128 tokens")):
        rows += [(f"{NAMES[a]}, {what}", seeds(f"{base}/{a}_s{{s}}/last/linked_gate{tag}.json"))
                 for a in ("free", "sd", "routed", "shuffled_sd")]
    L += gate_table(rows, GATES)

    L += ["## 3. CounterFact: baselines with alpha chosen on dev under the same gate", ""]
    L += gate_table([("cosine", [x for x in [load("results/linked_gate_counterfact2_cosine.json")] if x]),
                     ("SparseCL", seeds("results/linked_gate_counterfact2_sparsecl_s{s}.json"))],
                    (("none", "no binding"), ("oracle", "gold subject")))

    L += ["## 4. CounterFact: the three training choices, removed one at a time", ""]
    L += explain_table([(NAMES["sd"], "kg/runs_cf2/sd_s{s}/last")]
                       + [(NAMES[a], f"kg/runs_abl/{a}_s{{s}}/last") for a in ("abl_sigmoid", "abl_joint", "abl_unbounded")]
                       + [(NAMES["prop"], "kg/runs_cf2/prop_s{s}/last")])

    L += ["## 5. T-REx: 64 against 128 tokens", ""]
    lc = load("results/length_check.json") or {}
    if lc:
        L += ["| Texts | Mean tokens | Longest | Cut at 64 | Object lost at 64 | Cut at 128 | Object lost at 128 |", "| --- " * 7 + "|"]
        L += [f"| {k} | {r['mean_tokens']} | {r['longest']} | " + " | ".join(
            f"{100 * r[x]:.1f}%" if x in r else "-" for x in ("cut_at_64", "object_lost_at_64", "cut_at_128", "object_lost_at_128")) + " |"
            for k, r in lc.items()]
        L.append("")
    L += explain_table([(f"{NAMES[a]}, {n} tokens", f"{b}/{a}_s{{s}}/last") for a in ("free", "sd", "routed", "shuffled_sd")
                        for n, b in ((64, "kg/runs_trex2"), (128, "kg/runs_trex2_len128"))])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

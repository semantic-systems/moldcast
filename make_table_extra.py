"""
make_table_extra.py - the results of run_extra.sh as Markdown: every system on the three symmetric
benchmarks (python make_table_extra.py > results/extra_tables.md). Missing results show as "-".

Mean +- standard deviation over the seeds; p: Welch's t-test over seeds, MOLDCAST against the system.
"""
import argparse
import statistics

from make_table import SCL, load, ms, ndcg, scl_output

NAMES = {"vitaminc": "VitaminC", "counterfact2": "CounterFact", "trex2": "T-REx"}


def welch(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if min(len(a), len(b)) < 2 or statistics.pstdev(a) + statistics.pstdev(b) == 0:
        return "-"
    from scipy.stats import ttest_ind
    p = ttest_ind(a, b, equal_var=False).pvalue
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    S = ap.parse_args().seeds
    L = [f"# Every system on the three symmetric benchmarks (run_extra.sh; seeds {' '.join(map(str, S))})", ""]
    for ds, name in NAMES.items():
        ours, scl = load(f"results/extra/ours_{ds}.json") or {}, load(f"results/extra/sparsecl_{ds}.json") or {}
        nli = load(f"results/extra/nli_{ds}.json") or {}
        d = lambda src, k, tag, f: [src.get(f"{k}_s{s}{tag}", {}).get(f) for s in S]
        run = lambda arm, tag: [ndcg(f"cr/runs_extra/{arm}_{ds}_s{s}/last/eval_{ds}_test{tag}.json") for s in S]
        out = lambda qf: [scl_output(f"{SCL}/test_{ds}_bge_sparsity_s{s}{qf}/{ds}_parallel_output")[0] for s in S]
        rows = {"SparseCL": (scl, "sparsecl", out(""), out("_qf")),
                "Plain inner product (no clash form)": (ours, "ip16", run("ip16", ""), run("ip16", "_queryfree")),
                "MOLDCAST": (ours, "cr16", run("cr16", ""), run("cr16", "_queryfree"))}
        best_n, best_p = rows["MOLDCAST"][2], d(ours, "cr16", "", "pairwise")
        L += [f"## {name}", "",
              "| System | NDCG@10 | query-free | Pairwise (%) | query-free (%) | Test-only NDCG@10 | p, NDCG@10 | p, pairwise |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        c = ours.get("cosine", {})
        L.append(f"| Zero-shot cosine | {ms([ndcg(f'results/cos_{ds}_test.json', key='cosine')])} | - "
                 f"| {ms([c.get('pairwise')], 1, pct=True)} | - | {ms([c.get('test_only_ndcg10')])} | - | - |")
        for label, (src, k, n, q) in rows.items():
            p = d(src, k, "", "pairwise")
            L.append(f"| {label} | {ms(n)} | {ms(q)} | {ms(p, 1, pct=True)} | {ms(d(src, k, '_queryfree', 'pairwise'), 1, pct=True)} "
                     f"| {ms(d(src, k, '', 'test_only_ndcg10'))} "
                     + ("| - | - |" if label == "MOLDCAST" else f"| {welch(best_n, n)} | {welch(best_p, p)} |"))
        L += [f"| NLI cross-encoder, cosine top {nli.get('k', 100)} (not indexable) | {ms([nli.get('ndcg10')])} | - "
              f"| {ms([nli.get('pairwise')], 1, pct=True)} | - | {ms([nli.get('test_only_ndcg10')])} | - | - |", ""]
        n_done = {label: sum(x is not None for x in r[2]) for label, r in rows.items()}
        if any(v < len(S) for v in n_done.values()):
            L += ["Seeds finished: " + ", ".join(f"{k} {v}/{len(S)}" for k, v in n_done.items()), ""]
    L += ["SparseCL's query-free pairwise accuracy uses the alpha of its normal runs. The NLI model is one fixed",
          "model, so it has no standard deviation; its pairwise accuracy does not use cosine."]
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""
alpha_sweep.py - how retrieval depends on alpha, the weight of the clash, for trained models.

For each model, the clash vectors are computed once and the whole corpus is scored exactly for every
alpha of a wide grid (in units of the model's learned w_K / w_cos, from 1e-3 to 1e4 units), on dev
and test: NDCG@10, pairwise accuracy (target above confounder), test-only NDCG@10, and the share of
the top 10 (target excluded) that state the query's relation for another subject.

The question it answers: when property slots reach a lower pairwise accuracy than free slots at the
alpha chosen on dev, do they reach ~99% at a larger alpha, and what does that cost in NDCG (and is the
cost other-subject passages flooding the top 10)?

Writes one JSON per model (next to it, alpha_sweep.json) and, with --summary, a Markdown summary
over all models found plus a figure (if matplotlib is installed).

    python kg/alpha_sweep.py --models kg/runs_cf2/*_s*/last
    python kg/alpha_sweep.py --summary --runs kg/runs_cf2 --out results/alpha_sweep_cf2.md
"""
import argparse
import glob
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import Bench, metrics                          # noqa: E402
from model import SlotEncoder, query_vec, stored_vec         # noqa: E402

GRID = [x / 8 for x in range(-24, 33)]                       # log10 of alpha in units: 1e-3 .. 1e4
ARMS = ("prop", "sd", "routed", "free", "shuffled_sd", "shuffled_routed",
        "sd_bound", "routed_bound", "shuffled_sd_bound", "shuffled_routed_bound")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--runs", default="kg/runs_cf2")
    ap.add_argument("--tag", default="", help="output alpha_sweep_<tag>.json (e.g. another dataset)")
    ap.add_argument("--out", default="results/alpha_sweep_cf2.md")
    return ap.parse_args()


def sweep(path, B, args, dev):
    model = SlotEncoder.load(path).to(dev).eval()
    a, v, sP = model.encode(B.ptext, args.bs, dev, subject=True)
    M = stored_vec(a, v, sP)
    unit = model.k_scale()
    res = dict(model=path, alpha_unit=unit, grid=[], dev={}, test={})
    K = {}
    for split, sp in B.splits.items():
        aq, vq, sQ = model.encode(sp["qtext"], args.bs, dev, subject=True)
        K[split] = query_vec(aq, vq, sQ)
    alphas = [0.0] + [unit * 10 ** g for g in GRID]
    res["grid"] = alphas
    for split in ("dev", "test"):
        rows = [metrics(B, B.splits[split], K[split], M, al, dev, args.chunk) for al in alphas]
        res[split] = {k: [r[k] for r in rows] for k in rows[0]}
    # the protocol's alpha (best dev NDCG) and the alpha that maximises dev pairwise accuracy
    d = res["dev"]
    i_nd = max(range(len(alphas)), key=lambda i: (d["ndcg10"][i], -i))
    i_pw = max(range(len(alphas)), key=lambda i: (d["pairwise"][i], d["ndcg10"][i]))
    t = res["test"]
    res["at_dev_ndcg"] = dict(alpha=alphas[i_nd], **{k: t[k][i_nd] for k in t})
    res["at_dev_pairwise"] = dict(alpha=alphas[i_pw], **{k: t[k][i_pw] for k in t})
    res["test_max_pairwise"] = max(t["pairwise"])
    res["test_max_ndcg10"] = max(t["ndcg10"])
    out = os.path.join(path, f"alpha_sweep{'_' + args.tag if args.tag else ''}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"{path}: at dev-NDCG alpha: NDCG {t['ndcg10'][i_nd]:.3f} pairwise {t['pairwise'][i_nd]:.3f}; "
          f"at dev-pairwise alpha: NDCG {t['ndcg10'][i_pw]:.3f} pairwise {t['pairwise'][i_pw]:.3f}; "
          f"max test pairwise {res['test_max_pairwise']:.3f}", flush=True)
    return res


def ms(vals, d=3, pct=False):
    vals = [x for x in vals if x is not None]
    if not vals:
        return "-"
    k = 100 if pct else 1
    m = statistics.mean(vals) * k
    return f"{m:.{d}f}" if len(vals) == 1 else f"{m:.{d}f} ± {statistics.stdev(vals) * k:.{d}f}"


def summary(args):
    R = {arm: [json.load(open(f)) for f in sorted(glob.glob(f"{args.runs}/{arm}_s*/last/alpha_sweep{'_' + args.tag if args.tag else ''}.json"))]
         for arm in ARMS}
    L = ["# Alpha sweep (test; alpha chosen on dev)", "",
         "At dev-NDCG alpha: the protocol of the paper. At dev-pairwise alpha: the alpha that maximises "
         "pairwise accuracy on dev. Max pairwise: the best over the whole grid on test (an upper bound, not "
         "a protocol).", "",
         "| Arm | At dev-NDCG α: NDCG@10 / pairwise (%) / top-10 false clashes (%) "
         "| At dev-pairwise α: NDCG@10 / pairwise (%) / top-10 false clashes (%) | Max pairwise on test (%) "
         "| α ratio (dev-pairwise / dev-NDCG) |", "| --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        rs = R[arm]
        if not rs:
            continue
        g = lambda where, k: [r[where][k] for r in rs]
        ratio = [r["at_dev_pairwise"]["alpha"] / r["at_dev_ndcg"]["alpha"] if r["at_dev_ndcg"]["alpha"] else None
                 for r in rs]
        L.append(f"| {arm} | {ms(g('at_dev_ndcg', 'ndcg10'))} / {ms(g('at_dev_ndcg', 'pairwise'), 1, True)} / "
                 f"{ms(g('at_dev_ndcg', 'top10_false_clash'), 1, True)} | {ms(g('at_dev_pairwise', 'ndcg10'))} / "
                 f"{ms(g('at_dev_pairwise', 'pairwise'), 1, True)} / {ms(g('at_dev_pairwise', 'top10_false_clash'), 1, True)} "
                 f"| {ms([r['test_max_pairwise'] for r in rs], 1, True)} | {ms(ratio, 1)} |")
    # the curves of seed 0 as a table
    L += ["", "## Curves (seed 0, test): NDCG@10 / pairwise (%) / top-10 false clashes (%) by alpha (units)", ""]
    heads = [arm for arm in ARMS if R[arm]]
    L += ["| log10 α (units) | " + " | ".join(heads) + " |", "| --- |" + " --- |" * len(heads)]
    for j, gexp in enumerate(GRID):
        if j % 4:
            continue
        cells = []
        for arm in heads:
            t = R[arm][0]["test"]
            if len(t["ndcg10"]) != len(GRID) + 1:       # swept on an older grid: rerun the sweep
                cells.append("-")
                continue
            cells.append(f"{t['ndcg10'][j + 1]:.3f} / {100 * t['pairwise'][j + 1]:.1f} / {100 * t['top10_false_clash'][j + 1]:.0f}")
        L.append(f"| {gexp:+.1f} | " + " | ".join(cells) + " |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figure")
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for arm in heads:
        t = R[arm][0]["test"]
        if len(t["ndcg10"]) != len(GRID) + 1:
            continue
        for k, key in enumerate(("ndcg10", "pairwise", "top10_false_clash")):
            ax[k].plot(GRID, t[key][1:], label=arm)
    for k, title in enumerate(("NDCG@10", "pairwise accuracy", "top-10 false clashes")):
        ax[k].set_title(title)
        ax[k].set_xlabel("log10 alpha (units of w_K / w_cos)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    png = args.out.replace(".md", ".png")
    fig.savefig(png, dpi=150)
    print("saved", png)


def main():
    args = parse()
    if args.models:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        B = Bench(args, dev)
        for p in args.models:
            if os.path.exists(os.path.join(p, "model.pt")):
                sweep(p, B, args, dev)
    if args.summary:
        summary(args)


if __name__ == "__main__":
    main()

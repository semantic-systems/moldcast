"""
entity_gate.py - bind the clash to subjects with entity IDs (evaluation only, no retraining).

The alpha sweep showed that property slots rank the contradiction above its confounder for ~99.7% of
queries at a larger alpha, but that every passage stating the same property for ANOTHER subject then
clashes too and floods the top 10. Here the clash only counts between texts about the same entity:

    F(q, d) = cos(q, d) + alpha * [id(q) = id(d)] * K(q, d)

still one inner product (the subject as a one-hot vector over entities: m(d) is stored in the block
of its entity, i.e. the index is partitioned by entity). Gates compared:

  none       the clash as trained (round 2 / round 3)
  oracle     the gold subject of each text (CounterFact's subject string; it appears verbatim in every
             text of the benchmark, so this is a best case for any entity linker)
  hashB      subjects hashed into B buckets (a dense index of fixed size; other subjects collide with
             probability ~1/B)

For each model and gate, alpha is swept (1e-3 .. 1e4 units of w_K / w_cos, 8 values per decade) and
chosen on dev, once for NDCG@10 (the paper's protocol) and once for pairwise accuracy; test metrics
at both. Baselines (--baselines):
  cosine, cosine + subject filter (same-subject passages first, ordered by cosine)
  SparseCL with and without the oracle gate on its sparsity term, from the embedding dumps of its own
  test script (test split only: alpha is SparseCL's own, and the best alpha on test is reported as an
  upper bound, marked as such)

    python kg/entity_gate.py --models kg/runs_cf2/*_s*/last
    python kg/entity_gate.py --baselines
    python kg/entity_gate.py --summary --out results/entity_gate_cf2.md
"""
import argparse
import glob
import hashlib
import json
import math
import os
import pickle
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import Bench                                   # noqa: E402
from model import SlotEncoder, query_vec, stored_vec         # noqa: E402

GRID = [x / 8 for x in range(-24, 33)]                       # log10 alpha in units: 1e-3 .. 1e4
ARMS = ("prop", "sd", "routed", "free", "shuffled_sd", "shuffled_routed",
        "sd_bound", "routed_bound", "shuffled_sd_bound", "shuffled_routed_bound")
GATES_DEFAULT = ("none", "oracle", "hash16", "hash256", "hash4096")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--gates", nargs="+", default=list(GATES_DEFAULT))
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--sparsecl_dumps", default="results/sparsecl_cf2_emb_s{seed}.npz")
    ap.add_argument("--sparsecl_outputs", default="sparsecl_repo/test_results/test_{dataset}_bge_sparsity_s{seed}"
                                                  "/{dataset}_parallel_output")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--runs", default="kg/runs_cf2")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--tag", default="", help="output names with _<tag> (e.g. another dataset)")
    ap.add_argument("--no_sparsecl", action="store_true")
    ap.add_argument("--subset", default=None, help="record ids (one per line): restrict the test split")
    ap.add_argument("--out", default="results/entity_gate_cf2.md")
    return ap.parse_args()


def _t(args):
    return "_" + args.tag if args.tag else ""


# ---------------------------------------------------------------- gates and metrics
def bucket(name, B):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % B


def gate_keys(gate, subj_names_q, subj_names_p):
    """integer keys for queries and passages; the gate is key_q == key_p."""
    if gate == "oracle":
        idx = {s: i for i, s in enumerate(sorted(set(subj_names_q) | set(subj_names_p)))}
        return torch.tensor([idx[s] for s in subj_names_q]), torch.tensor([idx[s] for s in subj_names_p])
    if gate.startswith("hash"):
        B = int(gate[4:])
        return (torch.tensor([bucket(s, B) for s in subj_names_q]),
                torch.tensor([bucket(s, B) for s in subj_names_p]))
    raise ValueError(gate)


def metrics(C, X, alpha, ti, ci, is_test, p_rel, p_subj, q_rel, q_subj, chunk):
    """C: cosine (Q, P); X: the gated clash term (Q, P) or None; all on one device."""
    nd, ndt, pair, false = [], [], [], []
    for s in range(0, C.size(0), chunk):
        e = min(s + chunk, C.size(0))
        S = C[s:e] if X is None or alpha == 0 else C[s:e] + alpha * X[s:e]
        t, c = ti[s:e], ci[s:e]
        st, sc = S.gather(1, t[:, None]), S.gather(1, c[:, None])
        above = S > st
        r = above.sum(1) + 1
        rt = (above & is_test[None]).sum(1) + 1
        f = lambda rr: torch.where(rr <= 10, 1 / torch.log2(rr.float() + 1), torch.zeros_like(rr, dtype=torch.float))
        nd.append(f(r))
        ndt.append(f(rt))
        pair.append((st > sc).flatten().float())
        top = S.topk(10, dim=1).indices
        notgt = top != t[:, None]
        fc = (p_rel[top] == q_rel[s:e, None]) & (p_subj[top] != q_subj[s:e, None]) & notgt
        false.append(fc.sum(1).float() / notgt.sum(1).clamp_min(1).float())
    m = lambda x: float(torch.cat(x).mean())
    return dict(ndcg10=m(nd), test_only_ndcg10=m(ndt), pairwise=m(pair), top10_false_clash=m(false))


def choose(dev_rows, test_rows, alphas):
    i_nd = max(range(len(alphas)), key=lambda i: (dev_rows[i]["ndcg10"], -i))
    i_pw = max(range(len(alphas)), key=lambda i: (dev_rows[i]["pairwise"], dev_rows[i]["ndcg10"]))
    return dict(at_dev_ndcg=dict(alpha=alphas[i_nd], **test_rows[i_nd]),
                at_dev_pairwise=dict(alpha=alphas[i_pw], **test_rows[i_pw]),
                test_curve={k: [r[k] for r in test_rows] for k in test_rows[0]})


# ---------------------------------------------------------------- our models
def split_tensors(B, split, dev):
    sp = B.splits[split]
    Q = B.lab["queries"]
    return dict(C=(sp["Qc"].to(dev) @ B.Pc.to(dev).T), ti=sp["ti"].to(dev), ci=sp["ci"].to(dev),
                q_rel=sp["rel"].to(dev), q_subj=sp["subj"].to(dev),
                subj_names=[Q[q]["subject"] for q in sp["qids"]])


def run_model(path, B, T, args, dev):
    model = SlotEncoder.load(path).to(dev).eval()
    a, v, sP = model.encode(B.ptext, args.bs, dev, subject=True)
    M = stored_vec(a, v, sP).to(dev)
    unit = model.k_scale()
    alphas = [0.0] + [unit * 10 ** g for g in GRID]
    P = B.lab["passages"]
    p_names = [P[p]["subject"] for p in B.pids]
    common = dict(is_test=B.is_test.to(dev), p_rel=B.p_rel.to(dev), p_subj=B.p_subj.to(dev), chunk=args.chunk)
    KM = {}
    for split in ("dev", "test"):
        aq, vq, sQ = model.encode(B.splits[split]["qtext"], args.bs, dev, subject=True)
        KM[split] = query_vec(aq, vq, sQ).to(dev) @ M.T                      # (Q, P) clash
    res = dict(model=path, alpha_unit=unit, grid=alphas, gates={})
    for gate in args.gates:
        rows = {}
        for split in ("dev", "test"):
            t = T[split]
            X = KM[split]
            if gate != "none":
                kq, kp = gate_keys(gate, t["subj_names"], p_names)
                X = X * (kq.to(dev)[:, None] == kp.to(dev)[None]).float()
            rows[split] = [metrics(t["C"], X, al, t["ti"], t["ci"], q_rel=t["q_rel"], q_subj=t["q_subj"], **common)
                           for al in alphas]
            del X
        res["gates"][gate] = choose(rows["dev"], rows["test"], alphas)
        g = res["gates"][gate]
        print(f"{path} [{gate}]: dev-NDCG alpha -> NDCG {g['at_dev_ndcg']['ndcg10']:.3f} pairwise "
              f"{g['at_dev_ndcg']['pairwise']:.3f} false {g['at_dev_ndcg']['top10_false_clash']:.3f}; "
              f"dev-pairwise alpha -> NDCG {g['at_dev_pairwise']['ndcg10']:.3f} pairwise "
              f"{g['at_dev_pairwise']['pairwise']:.3f}", flush=True)
    json.dump(res, open(os.path.join(path, f"entity_gate{_t(args)}.json"), "w"), indent=1)


# ---------------------------------------------------------------- baselines
def run_cosine(B, T, args, dev):
    P = B.lab["passages"]
    p_names = [P[p]["subject"] for p in B.pids]
    common = dict(is_test=B.is_test.to(dev), p_rel=B.p_rel.to(dev), p_subj=B.p_subj.to(dev), chunk=args.chunk)
    res = {}
    for name in ("cosine", "cosine_subject_filter"):
        t = T["test"]
        X = None
        if name == "cosine_subject_filter":       # same-subject passages first, ordered by cosine
            kq, kp = gate_keys("oracle", t["subj_names"], p_names)
            X = (kq.to(dev)[:, None] == kp.to(dev)[None]).float()
        res[name] = metrics(t["C"], X, 10.0, t["ti"], t["ci"], q_rel=t["q_rel"], q_subj=t["q_subj"], **common)
        print(name, res[name], flush=True)
    os.makedirs(args.results_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.results_dir, f"entity_gate_cosine{_t(args)}.json"), "w"), indent=1)


def their_alpha(path):
    try:
        for line in open(path):
            if line.startswith("final alpha"):
                return float(line.split()[2])
    except OSError:
        pass
    return None


def hoyer(diff, sqrt_dim):
    l1, l2 = diff.abs().sum(-1), diff.norm(dim=-1)
    h = (sqrt_dim - l1 / l2.clamp_min(1e-12)) / (sqrt_dim - 1)
    return torch.where(l2 < 1e-3, torch.full_like(h, -1e9), h)


def run_sparsecl(args, dev):
    lab = json.load(open(os.path.join(args.data, f"{args.dataset}_labels.json")))
    with open(os.path.join(args.data, f"{args.dataset}_test_retrieval_gpt4_final.pkl"), "rb") as f:
        pickle.load(f)
        pickle.load(f)
        qrels = pickle.load(f)
    for s in args.seeds:
        path = args.sparsecl_dumps.format(seed=s)
        if not os.path.exists(path):
            print("no SparseCL dump:", path)
            continue
        z = np.load(path)
        pids, qids = [str(p) for p in z["pids"]], [str(q) for q in z["qids"]]
        pos, qpos = {p: i for i, p in enumerate(pids)}, {q: i for i, q in enumerate(qids)}
        tq = [q for q in qrels if q in qpos]
        qi = torch.tensor([qpos[q] for q in tq])
        ti = torch.tensor([pos[next(iter(qrels[q]))] for q in tq]).to(dev)
        ci = torch.tensor([pos[q.replace("-q", "-", 1)] for q in tq]).to(dev)
        P, Q = lab["passages"], lab["queries"]
        subj = {x: i for i, x in enumerate(sorted({P[p]["subject"] for p in pids} | {Q[q]["subject"] for q in tq}))}
        p_subj = torch.tensor([subj[P[p]["subject"]] for p in pids]).to(dev)
        q_subj = torch.tensor([subj[Q[q]["subject"]] for q in tq]).to(dev)
        p_rel = torch.tensor([P[p]["relation"] for p in pids]).to(dev)
        q_rel = torch.tensor([Q[q]["relation"] for q in tq]).to(dev)
        is_test = torch.tensor([p.startswith("test-") for p in pids]).to(dev)
        cd = torch.tensor(z["cos_d"], dtype=torch.float32, device=dev)
        cq = torch.tensor(z["cos_q"], dtype=torch.float32, device=dev)[qi.to(dev)]
        cd, cq = cd / cd.norm(dim=1, keepdim=True), cq / cq.norm(dim=1, keepdim=True)
        C = cq @ cd.T
        sd = torch.tensor(z["sp_d"], dtype=torch.float32, device=dev)
        sq = torch.tensor(z["sp_q"], dtype=torch.float32, device=dev)[qi.to(dev)]
        sqrt_dim = math.sqrt(sd.size(1))
        H = torch.empty_like(C)
        for a in range(0, len(tq), 8):
            H[a:a + 8] = hoyer(sd[None] - sq[a:a + 8, None], sqrt_dim)
        G = (q_subj[:, None] == p_subj[None]).float()
        al0 = their_alpha(args.sparsecl_outputs.format(seed=s, dataset=args.dataset))
        alphas = [0.0] + [10 ** (x / 8) for x in range(-24, 17)]          # 1e-3 .. 1e2 (absolute)
        common = dict(is_test=is_test, p_rel=p_rel, p_subj=p_subj, q_rel=q_rel, q_subj=q_subj, chunk=args.chunk)
        res = dict(seed=s, their_alpha=al0)
        for name, X in (("none", H), ("oracle", H * G)):
            X = torch.where(X < -1e8, torch.full_like(X, -1e9), X)
            rows = [metrics(C, X, al, ti, ci, **common) for al in alphas]
            best = max(range(len(alphas)), key=lambda i: (rows[i]["ndcg10"], -i))
            bestp = max(range(len(alphas)), key=lambda i: (rows[i]["pairwise"], rows[i]["ndcg10"]))
            res[name] = dict(at_their_alpha=metrics(C, X, al0, ti, ci, **common) if al0 is not None else None,
                             best_test_ndcg=dict(alpha=alphas[best], **rows[best]),
                             best_test_pairwise=dict(alpha=alphas[bestp], **rows[bestp]))
            print(f"SparseCL s{s} [{name}]:", {k: v for k, v in res[name].items()}, flush=True)
        os.makedirs(args.results_dir, exist_ok=True)
        json.dump(res, open(os.path.join(args.results_dir, f"entity_gate_sparsecl_s{s}.json"), "w"), indent=1)


# ---------------------------------------------------------------- summary
def ms(vals, d=3, pct=False):
    vals = [x for x in vals if isinstance(x, (int, float))]
    if not vals:
        return "-"
    k = 100 if pct else 1
    m = statistics.mean(vals) * k
    return f"{m:.{d}f}" if len(vals) == 1 else f"{m:.{d}f} ± {statistics.stdev(vals) * k:.{d}f}"


def summary(args):
    R = {arm: [json.load(open(f)) for f in sorted(glob.glob(f"{args.runs}/{arm}_s*/last/entity_gate{_t(args)}.json"))]
         for arm in ARMS}
    L = ["# Subject binding with entity IDs (test; alpha chosen on dev)", "",
         "Gate: none = the clash as trained; oracle = clash only between texts about the same entity (gold "
         "subject; a best case); hashB = subjects hashed into B buckets. Protocol α: best dev NDCG@10. "
         "Pairwise α: best dev pairwise accuracy.", "",
         "| Arm | Gate | Protocol α: NDCG@10 | Pairwise (%) | Test-only NDCG@10 | Top-10 false clashes (%) "
         "| Pairwise α: NDCG@10 | Pairwise (%) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        for gate in GATES_DEFAULT:
            rs = [r["gates"][gate] for r in R[arm] if gate in r.get("gates", {})]
            if not rs:
                continue
            g = lambda where, k: [r[where][k] for r in rs]
            L.append(f"| {arm} | {gate} | {ms(g('at_dev_ndcg', 'ndcg10'))} | {ms(g('at_dev_ndcg', 'pairwise'), 1, True)} "
                     f"| {ms(g('at_dev_ndcg', 'test_only_ndcg10'))} | {ms(g('at_dev_ndcg', 'top10_false_clash'), 1, True)} "
                     f"| {ms(g('at_dev_pairwise', 'ndcg10'))} | {ms(g('at_dev_pairwise', 'pairwise'), 1, True)} |")
    cf = os.path.join(args.results_dir, f"entity_gate_cosine{_t(args)}.json")
    cos = json.load(open(cf)) if os.path.exists(cf) else {}
    if cos:
        L += ["", "## Baselines without a clash (test)", "", "| System | NDCG@10 | Pairwise (%) | Test-only NDCG@10 |",
              "| --- | --- | --- | --- |"]
        for k, name in (("cosine", "cosine"), ("cosine_subject_filter", "cosine + oracle subject filter")):
            x = cos.get(k, {})
            L.append(f"| {name} | {ms([x.get('ndcg10')])} | {ms([x.get('pairwise')], 1, True)} "
                     f"| {ms([x.get('test_only_ndcg10')])} |")
    sc = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.results_dir, "entity_gate_sparsecl_s*.json")))]
    if sc:
        L += ["", "## SparseCL with the same gate on its sparsity term (test split only)", "",
              "Its own alpha (chosen by its dev search, without a gate) and, as an upper bound, the best alpha on test.", "",
              "| Gate | Its α: NDCG@10 | Its α: pairwise (%) | Best test α: NDCG@10 | Best test α: pairwise (%) |",
              "| --- | --- | --- | --- | --- |"]
        for gate in ("none", "oracle"):
            g = lambda where, k: [(r[gate][where] or {}).get(k) for r in sc]
            L.append(f"| {gate} | {ms(g('at_their_alpha', 'ndcg10'))} | {ms(g('at_their_alpha', 'pairwise'), 1, True)} "
                     f"| {ms(g('best_test_ndcg', 'ndcg10'))} | {ms(g('best_test_ndcg', 'pairwise'), 1, True)} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.models or args.baselines:
        B = Bench(args, dev)
        T = {split: split_tensors(B, split, dev) for split in ("dev", "test")}
        for p in args.models:
            if os.path.exists(os.path.join(p, "model.pt")):
                run_model(p, B, T, args, dev)
        if args.baselines:
            run_cosine(B, T, args, dev)
            if not args.no_sparsecl:
                run_sparsecl(args, dev)
    if args.summary:
        summary(args)


if __name__ == "__main__":
    main()

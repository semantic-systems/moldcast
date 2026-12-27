"""
evaluate.py - retrieval on the CounterFact benchmark, by exact search over the whole corpus (the
union of all splits) with the single inner product [cos, alpha k(q)] . [u_d, m(d)].

  ndcg10           NDCG@10 (one relevant passage per query)
  pairwise         share of queries whose target scores above its confounder
  test_only_ndcg10 NDCG@10 against the test split's passages only (never seen in training)
  top10_false_clash  share of the top 10 (targets excluded) that state the query's relation for a
                   different subject: passages that a property clash without subject binding
                   wrongly favours (the motivation for the next step of the paper)

Variants (alpha chosen on dev for each): normal; queryfree; hard = every text uses only its most
committed slot; oracle = every text uses only the slot of its gold relation (supervised models): if
retrieval stays high, the property slots alone hold what is needed.

alpha is chosen on dev (grid in units of the model's learned w_K / w_cos), separately for the
query-free control (every query's clash vector replaced by the split's average one).

    python kg/evaluate.py --model kg/runs/prop_s0/last --out kg/runs/prop_s0/last/eval.json
    python kg/evaluate.py --cosine_only --out results/cosine.json     # + the bge linear probe
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import full_corpus, labels, query_triples, read_split    # noqa: E402
from model import SlotEncoder, clash_matrix, cos_embed, query_vec, stored_vec   # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    ap.add_argument("--model", default=None)
    ap.add_argument("--cosine_only", action="store_true")
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--subset", default=None,
                    help="file with one record id per line: test queries restricted to these records")
    ap.add_argument("--variants", default="normal,queryfree,hard,oracle",
                    help="normal; queryfree (average query clash vector); hard (one-hot argmax "
                         "commitments); oracle (one-hot gold relation: the property slot alone)")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def load_subset(path):
    """record ids (one per line) or None."""
    if not path:
        return None
    return {l.strip() for l in open(path) if l.strip()}


class Bench:
    def __init__(self, args, dev):
        self.lab = labels(args.data, args.dataset)
        corpus = full_corpus(args.data, args.dataset)
        self.pids = list(corpus)
        self.ptext = [corpus[p] for p in self.pids]
        self.pos = {p: i for i, p in enumerate(self.pids)}
        P = self.lab["passages"]
        self.p_rel = torch.tensor([P[p]["relation"] for p in self.pids])
        subj = {s: i for i, s in enumerate(sorted({P[p]["subject"] for p in self.pids}))}
        self.subj_index = subj
        self.p_subj = torch.tensor([subj[P[p]["subject"]] for p in self.pids])
        self.is_test = torch.tensor([p.startswith("test-") for p in self.pids])
        self.Pc = cos_embed(args.cos_model, self.ptext, args.cache_dir, dev=dev)
        self.splits = {}
        keep = load_subset(getattr(args, "subset", None))
        for split in ("dev", "test"):
            tri = query_triples(args.data, args.dataset, split)
            Q = self.lab["queries"]
            if split == "test" and keep is not None:
                tri = [t for t in tri if Q[t[0]]["record"] in keep]
            self.splits[split] = dict(
                qids=[q for q, _, _, _ in tri], qtext=[t for _, t, _, _ in tri],
                ti=torch.tensor([self.pos[t] for _, _, t, _ in tri]),
                ci=torch.tensor([self.pos[c] for _, _, _, c in tri]),
                rel=torch.tensor([Q[q]["relation"] for q, _, _, _ in tri]),
                subj=torch.tensor([subj[Q[q]["subject"]] for q, _, _, _ in tri]),
                Qc=cos_embed(args.cos_model, [t for _, t, _, _ in tri], args.cache_dir, dev=dev))


def metrics(B, sp, Kq, M, alpha, dev, chunk):
    """exact scores over the whole corpus, in chunks of queries."""
    Pc = B.Pc.to(dev)
    Mm = M.to(dev) if M is not None else None
    is_test = B.is_test.to(dev)
    p_rel, p_subj = B.p_rel.to(dev), B.p_subj.to(dev)
    nd, nd_test, pair, false = [], [], [], []
    for s in range(0, len(sp["qids"]), chunk):
        e = min(s + chunk, len(sp["qids"]))
        S = sp["Qc"][s:e].to(dev) @ Pc.T
        if Mm is not None and alpha != 0:
            S = S + alpha * (Kq[s:e].to(dev) @ Mm.T)
        ti, ci = sp["ti"][s:e].to(dev), sp["ci"][s:e].to(dev)
        st = S.gather(1, ti[:, None])
        sc = S.gather(1, ci[:, None])
        above = S > st
        r = above.sum(1) + 1
        rt = (above & is_test[None]).sum(1) + 1
        nd.append(torch.where(r <= 10, 1 / torch.log2(r.float() + 1), torch.zeros_like(r, dtype=torch.float)))
        nd_test.append(torch.where(rt <= 10, 1 / torch.log2(rt.float() + 1), torch.zeros_like(rt, dtype=torch.float)))
        pair.append((st > sc).flatten().float())
        top = S.topk(10, dim=1).indices
        notgt = top != ti[:, None]
        fc = (p_rel[top] == sp["rel"][s:e, None].to(dev)) & (p_subj[top] != sp["subj"][s:e, None].to(dev)) & notgt
        false.append(fc.sum(1).float() / notgt.sum(1).clamp_min(1).float())
    m = lambda x: float(torch.cat(x).mean())
    return dict(ndcg10=m(nd), test_only_ndcg10=m(nd_test), pairwise=m(pair), top10_false_clash=m(false))


def bge_probe(B, args, dev):
    """E1 reference: a linear (softmax) probe on the frozen bge embeddings predicts the relation of
    a passage; trained on train passages, tested on test passages (all, and held-out templates)."""
    P = B.lab["passages"]
    tr = [i for i, p in enumerate(B.pids) if p.startswith("train-")]
    te = [i for i, p in enumerate(B.pids) if p.startswith("test-")]
    X, y = B.Pc[tr].to(dev), B.p_rel[tr].to(dev)
    n_rel = len(B.lab["relations"])
    W = torch.zeros(X.size(1), n_rel, device=dev, requires_grad=True)
    b = torch.zeros(n_rel, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + 1e-4 * W.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        pred = (B.Pc[te].to(dev) @ W + b).argmax(1).cpu()
    ok = pred == B.p_rel[te]
    held = torch.tensor([P[B.pids[i]]["heldout_template"] for i in te])
    return dict(argmax_acc=float(ok.float().mean()),
                argmax_acc_heldout=float(ok[held].float().mean()) if held.any() else None)


def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B = Bench(args, dev)
    res = dict(dataset=args.dataset, corpus=len(B.pids))
    if args.cosine_only:
        res["test"] = metrics(B, B.splits["test"], None, None, 0.0, dev, args.chunk)
        res["bge_probe"] = bge_probe(B, args, dev)
        print(json.dumps(res, indent=1))
    else:
        model = SlotEncoder.load(args.model).to(dev).eval()
        a, v, sP = model.encode(B.ptext, args.bs, dev, subject=True)
        M = stored_vec(a, v, sP)
        Kq, QA = {}, {}
        for split, sp in B.splits.items():
            aq, vq, sQ = model.encode(sp["qtext"], args.bs, dev, subject=True)
            QA[split] = (aq, vq, sQ)
            Kq[split] = query_vec(aq, vq, sQ)
            if split == "dev":           # the inner-product form equals the clash
                direct = clash_matrix(aq[:32], vq[:32], a[:64], v[:64],
                                      None if sQ is None else sQ[:32], None if sP is None else sP[:64])
                ip = Kq[split][:32] @ M[:64].T
                err = float((direct - ip).abs().max() / direct.abs().max().clamp_min(1e-9))
                res["inner_product_rel_error"] = err
                assert err < 1e-3, f"inner product != clash (relative error {err})"
        unit = model.k_scale()
        grid = [0.0] + [unit * 10 ** (x / 8) for x in range(-24, 21)]     # 1e-3 .. 10^2.5 units
        variants = args.variants.split(",")
        supervised = bool(model.config.get("supervised_slots")) and model.n == len(B.lab["relations"])
        n = model.n
        for name in variants:
            tag = "" if name == "normal" else "_" + name
            Mv = M
            if name in ("normal", "queryfree"):
                K = {s: (k.mean(0, keepdim=True).expand_as(k) if name == "queryfree" else k) for s, k in Kq.items()}
            elif name == "hard":        # one-hot commitments: the most committed slot only
                hard = lambda x: F.one_hot(x.argmax(1), n).float()
                Mv = stored_vec(hard(a), v, sP)
                K = {s: query_vec(hard(QA[s][0]), QA[s][1], QA[s][2]) for s in Kq}
            elif name == "oracle":      # one-hot gold relation: the property slot alone
                if not supervised:
                    continue
                Mv = stored_vec(F.one_hot(B.p_rel, n).float(), v, sP)
                K = {s: query_vec(F.one_hot(B.splits[s]["rel"], n).float(), QA[s][1], QA[s][2]) for s in Kq}
            else:
                raise SystemExit(f"unknown variant {name}")
            dev_res = [(al, metrics(B, B.splits["dev"], K["dev"], Mv, al, dev, args.chunk)) for al in grid]
            best_al, best = max(dev_res, key=lambda x: (x[1]["ndcg10"], -x[0]))
            res["alpha" + tag] = best_al
            res["dev" + tag] = best
            res["test" + tag] = metrics(B, B.splits["test"], K["test"], Mv, best_al, dev, args.chunk)
            print(name, "alpha", best_al, "test", res["test" + tag], flush=True)
        res["alpha_unit"] = unit
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

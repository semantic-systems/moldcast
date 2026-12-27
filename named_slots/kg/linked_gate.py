"""
linked_gate.py - entity binding with PREDICTED entities (evaluation only, no retraining).

entity_gate.py binds the clash with gold subject identifiers. Here the identifiers come from an entity
linker (kg/link_entities.py), which sees only the text. A sentence mentions several entities and the
linker does not say which one is the subject, so there are several ways to use its output:

  linked_soft    PRIMARY, fixed before running. Each text gets the unit-length vector of all entities
                 linked in it, and the clash is multiplied by the inner product of the two vectors.
                 Nothing has to be known about the subject, and the score stays ONE inner product:
                 F(q, d) = cos(q, d) + alpha <s_q, s_d> K(q, d) = cos + alpha <k(q) (x) s_q, m(d) (x) s_d>
  linked_any     the clash counts if the two texts share at least one linked entity
  linked_first   the clash counts if the first linked entity of both texts is the same
  linked_subject DIAGNOSTIC: the gold subject, but only in texts where the linker found it. The gap
                 to `oracle` is the cost of missed or wrong links; the gap to linked_soft is the cost of
                 not knowing which entity is the subject.
  none, oracle   as in entity_gate.py (oracle = gold subject identifiers)

A text without a usable link never clashes; cosine alone then decides.

alpha is chosen on dev for every system and every gate separately, SparseCL included. (In
entity_gate.py SparseCL kept the alpha of its own search, made without a gate, while our models were
re-tuned with it. That comparison was unfair to SparseCL; this script replaces it.)

    python kg/linked_gate.py --dataset trex2 --links data/trex2_links.json --models kg/runs_trex2/*_s*/last
    python kg/linked_gate.py --dataset trex2 --links data/trex2_links.json --baselines
    python kg/linked_gate.py --dataset trex2 --links data/trex2_links.json --linker_stats
"""
import argparse
import json
import math
import os
import pickle
import sys

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from entity_gate import GRID, choose, hoyer, metrics, split_tensors    # noqa: E402
from evaluate import Bench                                             # noqa: E402
from model import SlotEncoder, query_vec, stored_vec                   # noqa: E402

LINKED = ("linked_soft", "linked_any", "linked_first", "linked_subject")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="trex2")
    ap.add_argument("--links", default=None, help="output of link_entities.py; without it only none and oracle run")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--baselines", action="store_true", help="cosine, and SparseCL if its dumps exist")
    ap.add_argument("--linker_stats", action="store_true")
    ap.add_argument("--gates", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sparsecl_dumps", default="results/sparsecl_{dataset}_emb_s{seed}_{split}.npz")
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--tag", default="", help="suffix of the per-model output, e.g. trex2 for zero-shot models")
    return ap.parse_args()


# ---------------------------------------------------------------- gates
class Gates:
    """(queries, passages) -> a matrix in [0, 1] that multiplies the clash."""

    def __init__(self, lab, links):
        self.P, self.Q, self.links = lab["passages"], lab["queries"], links

    def gold(self, i):
        return (self.Q[i] if i in self.Q else self.P[i])["subject"]

    def ents(self, i):
        if i not in self.links:
            raise SystemExit(f"no links for text {i}: the links file belongs to another version of the benchmark")
        return [r[0] for r in self.links[i]]

    def sets(self, gate, i):
        """the identifiers that text i is filed under."""
        if gate == "oracle":
            return [self.gold(i)]
        e = self.ents(i)
        if gate in ("linked_soft", "linked_any"):
            return sorted(set(e))
        if gate == "linked_first":
            return e[:1]
        if gate == "linked_subject":
            g = self.gold(i)
            return [g] if g in e else []
        raise SystemExit(f"unknown gate {gate}")

    def matrix(self, gate, qids, pids):
        voc = {}

        def multi_hot(ids):
            r, c, x = [], [], []
            for n, i in enumerate(ids):
                s = self.sets(gate, i)
                for e in s:
                    r.append(n)
                    c.append(voc.setdefault(e, len(voc)))
                    x.append(1 / math.sqrt(len(s)) if gate == "linked_soft" else 1.0)
            return r, c, x
        a, b = multi_hot(qids), multi_hot(pids)
        V = max(1, len(voc))
        A = sp.csr_matrix((a[2], (a[0], a[1])), shape=(len(qids), V))
        B = sp.csr_matrix((b[2], (b[0], b[1])), shape=(len(pids), V))
        G = np.asarray((A @ B.T).todense(), dtype=np.float32)
        return torch.from_numpy(G if gate == "linked_soft" else (G > 0).astype(np.float32))


def linker_stats(G, B):
    """how good the linker is where it matters: finding the subject, and consistently."""
    out = {}
    ok = lambda i: G.gold(i) in G.ents(i)
    mean = lambda xs: sum(xs) / max(1, len(xs))
    for split in ("dev", "test"):
        s = B.splits[split]
        t = [B.pids[i] for i in s["ti"].tolist()]
        c = [B.pids[i] for i in s["ci"].tolist()]
        q = s["qids"]
        out[split] = dict(
            queries=len(q),
            query_has_entity=mean([bool(G.ents(i)) for i in q]),
            subject_found_in_query=mean([ok(i) for i in q]),
            subject_found_in_target=mean([ok(i) for i in t]),
            subject_found_in_both=mean([ok(i) and ok(j) for i, j in zip(q, t)]),
            first_entity_is_subject=mean([G.ents(i)[:1] == [G.gold(i)] for i in q]),
            query_and_target_share_an_entity=mean([bool(set(G.ents(i)) & set(G.ents(j))) for i, j in zip(q, t)]),
            query_and_confounder_share_an_entity=mean([bool(set(G.ents(i)) & set(G.ents(j))) for i, j in zip(q, c)]),
            entities_per_query=mean([len(set(G.ents(i))) for i in q]),
            other_passages_sharing_an_entity=float((G.matrix("linked_any", q, B.pids).sum(1)).mean()))
    return out


# ---------------------------------------------------------------- systems
def common(B, dev, args):
    return dict(is_test=B.is_test.to(dev), p_rel=B.p_rel.to(dev), p_subj=B.p_subj.to(dev), chunk=args.chunk)


def sweep(X, gate, G, B, T, alphas, args, dev):
    """X: {split: ungated clash (Q, P)} -> the metrics at the alpha chosen on dev under this gate."""
    rows = {}
    for split in ("dev", "test"):
        t = T[split]
        x = X[split] if gate == "none" else X[split] * G.matrix(gate, B.splits[split]["qids"], B.pids).to(dev)
        rows[split] = [metrics(t["C"], x, al, t["ti"], t["ci"], q_rel=t["q_rel"], q_subj=t["q_subj"],
                               **common(B, dev, args)) for al in alphas]
        del x
    r = choose(rows["dev"], rows["test"], alphas)
    r["alpha_at_grid_edge"] = r["at_dev_ndcg"]["alpha"] == alphas[-1]
    return r


def report(name, res, path):
    for gate, g in res["gates"].items():
        x = g["at_dev_ndcg"]
        print(f"{name} [{gate}]: NDCG@10 {x['ndcg10']:.3f}  pairwise {100 * x['pairwise']:.1f}  alpha {x['alpha']:.3g}"
              + ("  (alpha at the edge of the grid)" if g.get("alpha_at_grid_edge") else ""), flush=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)


def run_model(path, gates, G, B, T, args, dev):
    model = SlotEncoder.load(path).to(dev).eval()
    a, v, sP = model.encode(B.ptext, args.bs, dev, subject=True)
    M = stored_vec(a, v, sP).to(dev)
    X = {}
    for split in ("dev", "test"):
        aq, vq, sQ = model.encode(B.splits[split]["qtext"], args.bs, dev, subject=True)
        X[split] = query_vec(aq, vq, sQ).to(dev) @ M.T
    unit = model.k_scale()
    alphas = [0.0] + [unit * 10 ** g for g in GRID]
    res = dict(model=path, alpha_unit=unit, gates={g: sweep(X, g, G, B, T, alphas, args, dev) for g in gates})
    report(path, res, os.path.join(path, "linked_gate" + ("_" + args.tag if args.tag else "") + ".json"))


def run_cosine(gates, G, B, T, args, dev):
    """texts that pass the gate first, ordered by cosine: binding alone, without a clash."""
    res = dict(gates={})
    for gate in gates:
        t = T["test"]
        x = None if gate == "none" else (G.matrix(gate, B.splits["test"]["qids"], B.pids) > 0).float().to(dev)
        res["gates"][gate] = dict(at_dev_ndcg=dict(alpha=10.0, **metrics(
            t["C"], x, 10.0, t["ti"], t["ci"], q_rel=t["q_rel"], q_subj=t["q_subj"], **common(B, dev, args))))
    report("cosine", res, os.path.join(args.results_dir, f"linked_gate_{args.dataset}_cosine.json"))


def run_sparsecl(seed, gates, G, B, args, dev):
    """SparseCL's score from its own embeddings, with alpha chosen on dev under each gate."""
    X, T = {}, {}
    for split in ("dev", "test"):
        path = args.sparsecl_dumps.format(dataset=args.dataset, seed=seed, split=split)
        if not os.path.exists(path):
            print("no SparseCL embeddings:", path)
            return
        z = np.load(path)
        pos, qpos = {str(p): i for i, p in enumerate(z["pids"])}, {str(q): i for i, q in enumerate(z["qids"])}
        s = B.splits[split]
        miss = [p for p in B.pids if p not in pos] + [q for q in s["qids"] if q not in qpos]
        if miss:
            raise SystemExit(f"{path} lacks {len(miss)} texts of the benchmark, e.g. {miss[0]}")
        pi, qi = [pos[p] for p in B.pids], [qpos[q] for q in s["qids"]]
        f = lambda k, ix: torch.tensor(z[k][ix], dtype=torch.float32, device=dev)
        n = lambda x: x / x.norm(dim=1, keepdim=True)
        T[split] = dict(C=n(f("cos_q", qi)) @ n(f("cos_d", pi)).T, ti=s["ti"].to(dev), ci=s["ci"].to(dev),
                        q_rel=s["rel"].to(dev), q_subj=s["subj"].to(dev))
        D, Q = f("sp_d", pi), f("sp_q", qi)
        H = torch.empty_like(T[split]["C"])
        for a in range(0, len(qi), 8):
            H[a:a + 8] = hoyer(D[None] - Q[a:a + 8, None], math.sqrt(D.size(1)))
        # SparseCL scores (near-)identical embeddings -1e9; 0 keeps that "never a contradiction" finite
        # under a gate, since every other Hoyer value is >= 0
        X[split] = H.clamp_min(0.0)
    alphas = [0.0] + [10 ** (x / 8) for x in range(-24, 25)]          # 1e-3 .. 1e3 (absolute, as SparseCL's)
    res = dict(seed=seed, gates={g: sweep(X, g, G, B, T, alphas, args, dev) for g in gates})
    report(f"SparseCL s{seed}", res, os.path.join(args.results_dir, f"linked_gate_{args.dataset}_sparsecl_s{seed}.json"))


def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B = Bench(args, dev)
    links = json.load(open(args.links))["links"] if args.links else {}
    G = Gates(B.lab, links)
    gates = args.gates or (["none", "oracle"] + (list(LINKED) if links else []))
    if args.linker_stats:
        res = dict(meta=json.load(open(args.links))["meta"], **linker_stats(G, B))
        print(json.dumps(res, indent=1))
        os.makedirs(args.results_dir, exist_ok=True)
        json.dump(res, open(os.path.join(args.results_dir, f"linker_stats_{args.dataset}.json"), "w"), indent=1)
    if args.models or args.baselines:
        T = {s: split_tensors(B, s, dev) for s in ("dev", "test")}
        for p in args.models:
            run_model(p, gates, G, B, T, args, dev)
        if args.baselines:
            run_cosine(gates, G, B, T, args, dev)
            for s in args.seeds:
                run_sparsecl(s, gates, G, B, args, dev)


if __name__ == "__main__":
    main()

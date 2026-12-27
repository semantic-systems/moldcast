"""
explain.py - do the property slots really explain the clash? Experiments E1-E6 on the test split.

Slot -> relation mapping: for property-supervised models (prop, shuffled) slot c is relation c by
construction. For free slots, each slot is matched to one relation post hoc (Hungarian matching on
the dev split, maximising the slot's share of the clash on that relation's contradictions), which
gives the free model the best mapping it could have.

  E1 commitment   per-relation AUC of a_slot(r) on test passages (relation r vs the rest); argmax
                  accuracy (the most committed slot is the passage's relation), on all test passages
                  and on held-out templates
  E2 attribution  is the slot carrying the largest share of a contradiction's clash the gold relation?
                  (top-1 accuracy, chance 1/#relations) and the gold slot's mean share of the clash
  E3 ablation     switch one slot off (remove its clash term) -> drop in pairwise accuracy per
                  relation: a slot x relation matrix; does each relation's drop fall on its own slot?
  E4 values       are values object codes? nearest-centroid decoding of v_slot(r) to the object
                  (centroids from training passages, candidates = the relation's training objects);
                  gold-slot clash of same-object vs different-object passages (other subjects);
                  gold-slot clash of query vs confounder (paraphrase) vs query vs target
  E5 intervention on correctly decided queries: swap the gold-slot values of target and confounder
                  (does the decision flip?) vs swapping a random other slot; transplant into the
                  target's gold slot the training centroid of the query's own object (does the clash
                  vanish and the decision flip?) vs the centroid of another object of the relation
  E6 subjects     share of queries for which a passage with the same relation, another subject and
                  another object clashes at least as much as the true contradiction (no subject
                  binding yet: expected to be high)

    python kg/explain.py --model kg/runs/prop_s0/last --out kg/runs/prop_s0/last/explain.json
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import full_corpus, labels, query_triples    # noqa: E402
from model import SlotEncoder, clash_per_slot, cos_embed   # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", default=None, help="eval.json with the dev-chosen alpha (default: next to model)")
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max_train", type=int, default=40000, help="training passages for value centroids")
    ap.add_argument("--pairs", type=int, default=200000, help="sampled passage pairs for E4")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset", default=None, help="record ids (one per line): restrict the test split")
    ap.add_argument("--sweep", default=None, help="alpha_sweep json for E5 at the high alpha (default: next to model)")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def auc(scores, pos):
    """Mann-Whitney AUC (ties counted half)."""
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = torch.cat([scores[pos], scores[~pos]])
    ranks = r.argsort().argsort().float() + 1
    _, inv, cnt = torch.unique(r, return_inverse=True, return_counts=True)
    avg = torch.zeros(len(cnt)).index_add_(0, inv, ranks) / cnt.float()
    ranks = avg[inv]
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hungarian(M):
    """slot -> relation maximising the summed matrix entries (M: slots x relations)."""
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-M.numpy())
        out = {int(a): int(b) for a, b in zip(r, c)}
    except ImportError:                       # greedy fallback
        out, used = {}, set()
        for idx in M.flatten().argsort(descending=True).tolist():
            s, rr = divmod(idx, M.size(1))
            if s not in out and rr not in used:
                out[s] = rr
                used.add(rr)
    return out


def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)
    lab = labels(args.data, args.dataset)
    rels = lab["relations"]
    n_rel = len(rels)
    P, Q = lab["passages"], lab["queries"]
    model = SlotEncoder.load(args.model).to(dev).eval()
    n = model.n
    ev = json.load(open(args.eval or os.path.join(args.model, "eval.json")))
    alpha = ev["alpha"]
    corpus = full_corpus(args.data, args.dataset)
    pids = list(corpus)
    pos = {p: i for i, p in enumerate(pids)}
    Pc = cos_embed(args.cos_model, [corpus[p] for p in pids], args.cache_dir, dev=dev)

    keep = {l.strip() for l in open(args.subset) if l.strip()} if args.subset else None

    def split_data(split):
        tri = query_triples(args.data, args.dataset, split)
        if split == "test" and keep is not None:
            tri = [t for t in tri if Q[t[0]]["record"] in keep]
        qc = cos_embed(args.cos_model, [t for _, t, _, _ in tri], args.cache_dir, dev=dev)
        ti = [pos[t] for _, _, t, _ in tri]
        ci = [pos[c] for _, _, _, c in tri]
        aq, vq, sq = model.encode([t for _, t, _, _ in tri], args.bs, dev, subject=True)
        at, vt, st_ = model.encode([corpus[pids[i]] for i in ti], args.bs, dev, subject=True)
        ac, vc, sc_ = model.encode([corpus[pids[i]] for i in ci], args.bs, dev, subject=True)
        ones = torch.ones(len(tri))
        # subject similarity of each query with its target and its confounder (1 without binding)
        sig_t = ones if sq is None else (sq * st_).sum(-1)
        sig_c = ones if sq is None else (sq * sc_).sum(-1)
        return dict(tri=tri, aq=aq, vq=vq, at=at, vt=vt, ac=ac, vc=vc, sq=sq, sig_t=sig_t, sig_c=sig_c,
                    cos_t=(qc * Pc[ti]).sum(1), cos_c=(qc * Pc[ci]).sum(1),
                    rel=torch.tensor([Q[q]["relation"] for q, _, _, _ in tri]),
                    held=torch.tensor([Q[q]["heldout_template"] for q, _, _, _ in tri]))

    T = split_data("test")
    supervised = bool(model.config.get("supervised_slots"))
    if supervised:
        slot_rel = {c: c for c in range(n)}
    else:
        D = split_data("dev")
        s = clash_per_slot(D["aq"], D["vq"], D["at"], D["vt"]) * D["sig_t"][:, None]
        share = s / s.sum(1, keepdim=True).clamp_min(1e-12)
        M = torch.zeros(n, n_rel)
        for r in range(n_rel):
            m = D["rel"] == r
            if m.any():
                M[:, r] = share[m].mean(0)
        slot_rel = hungarian(M)
    rel_slot = {r: c for c, r in slot_rel.items()}
    map_rel = torch.tensor([slot_rel.get(c, -1) for c in range(n)])
    res = dict(model=args.model, supervised_slots=supervised, shuffled=bool(model.config.get("shuffled")),
               slot_relation={c: rels[r] for c, r in slot_rel.items()}, n_slots=n, n_relations=n_rel,
               alpha=alpha, chance=1 / n_rel)
    rel, held = T["rel"], T["held"]
    gold = torch.tensor([rel_slot.get(int(r), 0) for r in rel])
    covered = torch.tensor([int(r) in rel_slot for r in rel])
    idx = torch.arange(len(rel))

    # ---------------- E1: commitment on test passages
    test_p = [i for i, p in enumerate(pids) if p.startswith("test-")
              and (keep is None or P[p]["record"] in keep)]
    ap_, vp_, sp_ = model.encode([corpus[pids[i]] for i in test_p], args.bs, dev, subject=True)
    p_rel = torch.tensor([P[pids[i]]["relation"] for i in test_p])
    p_held = torch.tensor([P[pids[i]]["heldout_template"] for i in test_p])
    aucs = {rels[r]: auc(ap_[:, rel_slot[r]], p_rel == r) for r in range(n_rel) if r in rel_slot}
    pred = map_rel[ap_.argmax(1)]
    ok = pred == p_rel
    gold_p = torch.tensor([rel_slot.get(int(r), 0) for r in p_rel])
    on = ap_[torch.arange(len(p_rel)), gold_p]
    off = (ap_.sum(1) - on) / max(n - 1, 1)
    vals = [x for x in aucs.values() if x is not None]
    res["E1"] = dict(macro_auc=sum(vals) / len(vals), per_relation_auc=aucs,
                     argmax_acc=float(ok.float().mean()),
                     argmax_acc_heldout=float(ok[p_held].float().mean()) if p_held.any() else None,
                     commit_gold=float(on.mean()), commit_other=float(off.mean()))

    # ---------------- E2: attribution
    st = clash_per_slot(T["aq"], T["vq"], T["at"], T["vt"]) * T["sig_t"][:, None]   # (Q, n)
    sc = clash_per_slot(T["aq"], T["vq"], T["ac"], T["vc"]) * T["sig_c"][:, None]
    share = st / st.sum(1, keepdim=True).clamp_min(1e-12)
    dom = share.argmax(1)
    att = (map_rel[dom] == rel) & covered
    gshare = share[idx, gold]
    res["E2"] = dict(top1=float(att.float().mean()),
                     top1_heldout=float(att[held].float().mean()) if held.any() else None,
                     gold_share=float(gshare[covered].mean()),
                     per_relation={rels[r]: float(att[rel == r].float().mean()) for r in range(n_rel) if (rel == r).any()})

    # ---------------- E3: ablation matrix
    score_t = T["cos_t"] + alpha * st.sum(1) / n
    score_c = T["cos_c"] + alpha * sc.sum(1) / n
    correct = score_t > score_c
    acc_r = torch.tensor([correct[rel == r].float().mean() if (rel == r).any() else float("nan") for r in range(n_rel)])
    Dm = torch.zeros(n, n_rel)
    for j in range(n):
        okj = (score_t - alpha * st[:, j] / n) > (score_c - alpha * sc[:, j] / n)
        for r in range(n_rel):
            m = rel == r
            if m.any():
                Dm[j, r] = acc_r[r] - okj[m].float().mean()
    diag_share, argmax_hit, diag_drop, off_drop, diag_by_rel = [], [], [], [], {}
    for r in range(n_rel):
        if r not in rel_slot or not (rel == r).any():
            continue
        col = Dm[:, r].clamp_min(0)
        g = rel_slot[r]
        if col.sum() > 0:
            diag_share.append(float(col[g] / col.sum()))
            diag_by_rel[r] = diag_share[-1]
        argmax_hit.append(float(Dm[:, r].argmax() == g))
        diag_drop.append(float(Dm[g, r]))
        off_drop.append(float((Dm[:, r].sum() - Dm[g, r]) / max(n - 1, 1)))
    mean = lambda x: sum(x) / len(x) if x else None
    res["E3"] = dict(pairwise=float(correct.float().mean()), diag_share=mean(diag_share),
                     argmax_is_own_slot=mean(argmax_hit), mean_drop_own_slot=mean(diag_drop),
                     mean_drop_other_slot=mean(off_drop), matrix=Dm.tolist())

    # ---------------- E4: values as object codes
    train_p = [i for i, p in enumerate(pids) if p.startswith("train-")]
    rng.shuffle(train_p)
    train_p = train_p[:args.max_train]
    atr, vtr = model.encode([corpus[pids[i]] for i in train_p], args.bs, dev)
    sums, counts = {}, defaultdict(int)
    for j, i in enumerate(train_p):
        r, o = P[pids[i]]["relation"], P[pids[i]]["object"]
        if r not in rel_slot:
            continue
        x = vtr[j, rel_slot[r]]
        sums[(r, o)] = sums[(r, o)] + x if (r, o) in sums else x.clone()
        counts[(r, o)] += 1
    cent = {key: sums[key] / counts[key] for key in sums}
    # transplants use centroids rescaled to the model's value length (an average of unit-length
    # values is shorter than any real value, which would shrink the clash of any transplant)
    vn = model.config.get("value_norm") or 0
    cent_t = {key: (torch.nn.functional.normalize(c, dim=-1) * vn if vn else c) for key, c in cent.items()}
    by_rel = defaultdict(list)
    for (r, o) in cent:
        by_rel[r].append(o)
    C = {r: torch.stack([cent[(r, o)] for o in os_]) for r, os_ in by_rel.items()}
    top1, top5, chance = [], [], []
    for j, i in enumerate(test_p):
        r, o = P[pids[i]]["relation"], P[pids[i]]["object"]
        if r not in C or o not in by_rel[r]:
            continue
        d = (C[r] - vp_[j, rel_slot[r]]).pow(2).sum(-1)
        order = d.argsort().tolist()
        k = by_rel[r].index(o)
        top1.append(order[0] == k)
        top5.append(k in order[:5])
        chance.append(1 / len(order))
    # same object vs different object (different subjects), gold slot, test passages
    groups = defaultdict(list)
    for j, i in enumerate(test_p):
        groups[P[pids[i]]["relation"]].append(j)
    same_k, diff_k = [], []
    rels_with = [r for r, js in groups.items() if len(js) > 1 and r in rel_slot]
    for _ in range(args.pairs if rels_with else 0):
        r = rng.choice(rels_with)
        x, y = rng.sample(groups[r], 2)
        px, py = P[pids[test_p[x]]], P[pids[test_p[y]]]
        if px["subject"] == py["subject"]:
            continue
        g = rel_slot[r]
        kk = float(ap_[x, g] * ap_[y, g] * (vp_[x, g] - vp_[y, g]).pow(2).sum())
        (same_k if px["object"] == py["object"] else diff_k).append(kk)
    para = sc[idx, gold][covered].mean() / st[idx, gold][covered].mean().clamp_min(1e-12)
    res["E4"] = dict(decode_top1=mean([float(x) for x in top1]), decode_top5=mean([float(x) for x in top5]),
                     decode_chance=mean(chance), decoded_passages=len(top1),
                     same_object_clash_ratio=(mean(same_k) / max(mean(diff_k), 1e-12)) if same_k and diff_k else None,
                     same_object_pairs=len(same_k),
                     paraphrase_vs_contradiction_clash_ratio=float(para))

    # ---------------- E5: interventions (correctly decided queries)
    aq, vq, at, vt, ac, vc = T["aq"], T["vq"], T["at"], T["vt"], T["ac"], T["vc"]
    sig_t, sig_c = T["sig_t"], T["sig_c"]

    def term(i, c, a_d, v_d, sig):
        return float(aq[i, c] * a_d * (vq[i, c] - v_d).pow(2).sum() * sig)

    def e5(al):
        """the interventions at weight al; the same random choices at every al."""
        r5 = random.Random(args.seed + 5)
        s_t = T["cos_t"] + al * st.sum(1) / n
        s_c = T["cos_c"] + al * sc.sum(1) / n
        ok = s_t > s_c
        swap_g, swap_r, tr_q, tr_o, ratio_q, ratio_o, by_q = [], [], [], [], [], [], {}
        for i in ok.nonzero().flatten().tolist():
            if not covered[i]:
                continue
            g = int(gold[i])
            for c, out in ((g, swap_g), (r5.choice([x for x in range(n) if x != g]) if n > 1 else g, swap_r)):
                new_t = s_t[i] + al / n * (term(i, c, at[i, c], vc[i, c], sig_t[i]) - st[i, c])
                new_c = s_c[i] + al / n * (term(i, c, ac[i, c], vt[i, c], sig_c[i]) - sc[i, c])
                out.append(float(new_t <= new_c))
            by_q[i] = swap_g[-1]
            r = int(rel[i])
            qo = Q[T["tri"][i][0]]["object"]
            others = [o for o in by_rel.get(r, []) if o != qo]
            if (r, qo) in cent and others:
                for o, out, rat in ((qo, tr_q, ratio_q), (r5.choice(others), tr_o, ratio_o)):
                    new_term = term(i, g, at[i, g], cent_t[(r, o)], sig_t[i])
                    new_t = s_t[i] + al / n * (new_term - st[i, g])
                    out.append(float(new_t <= s_c[i]))
                    rat.append(new_term / max(float(st[i, g]), 1e-12))
        med = lambda x: sorted(x)[len(x) // 2] if x else None
        return dict(alpha=al, pairwise=float(ok.float().mean()), queries=len(swap_g),
                    swap_flip_gold=mean(swap_g), swap_flip_random_slot=mean(swap_r),
                    transplant_queries=len(tr_q), transplant_flip_query_object=mean(tr_q),
                    transplant_flip_other_object=mean(tr_o),
                    transplant_median_clash_ratio=med(ratio_q),
                    transplant_other_median_clash_ratio=med(ratio_o)), by_q

    res["E5_v2"] = True                    # transplants with rescaled centroids
    res["E5"], swap_by_q = e5(alpha)
    # the same interventions at the alpha that maximises dev pairwise accuracy (alpha_sweep.py)
    sw = args.sweep or os.path.join(args.model, "alpha_sweep.json")
    if os.path.exists(sw):
        res["E5_high_alpha"] = e5(json.load(open(sw))["at_dev_pairwise"]["alpha"])[0]

    # ---------------- by object type (round 1: hub slots for places and languages)
    gmap = lab.get("groups") or {}
    if not gmap:                      # labels of round 1 have no groups: the builder's table
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from build_counterfact import GROUP
        gmap = {p: GROUP.get(p, "other") for p in rels}
    qgroup = [gmap.get(rels[int(r)], "other") for r in rel]
    res["groups"] = {}
    for grp in sorted(set(qgroup)):
        m = torch.tensor([x == grp for x in qgroup])
        rs = [r for r in range(n_rel) if gmap.get(rels[r], "other") == grp]
        sw = [swap_by_q[i] for i in m.nonzero().flatten().tolist() if i in swap_by_q]
        res["groups"][grp] = dict(relations=[rels[r] for r in rs], queries=int(m.sum()),
                                  E2_top1=float(att[m].float().mean()), E2_gold_share=float(gshare[m & covered].mean()),
                                  E3_diag_share=mean([diag_by_rel[r] for r in rs if r in diag_by_rel]),
                                  E5_swap_flip_gold=mean(sw))
    # hubs: where do misattributed clashes go?
    wrong = (~att & covered).nonzero().flatten().tolist()
    cnt = torch.bincount(dom[wrong], minlength=n) if wrong else torch.zeros(n)
    top = cnt.argsort(descending=True)[:3].tolist()
    res["hubs"] = dict(misattributed=len(wrong),
                       top2_share=float(cnt[top[:2]].sum() / max(len(wrong), 1)),
                       top_slots=[dict(slot=rels[slot_rel[c]] if c in slot_rel else f"slot {c}",
                                       share=float(cnt[c] / max(len(wrong), 1))) for c in top])

    # ---------------- E6: no subject binding -> other subjects clash too
    false, n6 = 0, 0
    for i in range(len(rel)):
        r = int(rel[i])
        qd = Q[T["tri"][i][0]]
        cands = [j for j in groups.get(r, []) if P[pids[test_p[j]]]["subject"] != qd["subject"]
                 and P[pids[test_p[j]]]["object"] != qd["object"]]
        if not cands:
            continue
        j = rng.choice(cands)
        kx = float((aq[i] * ap_[j] * (vq[i] - vp_[j]).pow(2).sum(-1)).sum())
        if sp_ is not None:                   # subject binding: weighted by subject similarity
            kx *= float((T["sq"][i] * sp_[j]).sum())
        false += kx >= float(st[i].sum())
        n6 += 1
    res["E6"] = dict(false_clash_rate=false / max(n6, 1), queries=n6)

    # ---------------- readable explanations
    ex = []
    names = {r: [o for o in by_rel.get(r, [])] for r in by_rel}
    obj_str = {}
    for p in P.values():
        obj_str[(p["relation"], p["object"])] = p["object_str"]
    for i in correct.nonzero().flatten().tolist()[:args.examples]:
        q, qt, t, _ = T["tri"][i]
        r = int(rel[i])
        c = int(dom[i])

        def decode(v):
            if r not in C:
                return "-"
            return obj_str.get((r, names[r][int((C[r] - v).pow(2).sum(-1).argmin())]), "?")
        ex.append(dict(query=qt, target=corpus[t], gold_relation=rels[r],
                       clash_slot=rels[slot_rel[c]] if c in slot_rel else f"slot {c}",
                       clash_share=float(share[i, c]),
                       query_value_decodes_to=decode(vq[i, rel_slot[r]]) if r in rel_slot else "-",
                       target_value_decodes_to=decode(vt[i, rel_slot[r]]) if r in rel_slot else "-"))
    res["examples"] = ex
    out = args.out or os.path.join(args.model, "explain.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("E")}, indent=1, default=str)[:3000])
    print("saved", out)


if __name__ == "__main__":
    main()

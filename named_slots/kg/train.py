"""
train.py - train MOLDCAST on the CounterFact benchmark, in one of three arms:

  prop       property slots: n = number of relations, slot c tied to relation c by a BCE loss on
             the commitments (--commit_loss 1); values are NOT supervised (they are learned by the
             contrastive loss alone, so that what they encode is a finding)
  free       paper 1's model: free slots, no property loss, a floor on the mean commitment
             (--commit_loss 0 --floor 0.2); same n and k for a fair comparison
  shuffled   control: as prop, but every record gets the relation label of a random other record
             (--shuffle_labels), so slot c is tied to no real property

Round 2 adds three options against the "hub" slots of round 1 (a few slots carried the clash of
every relation whose objects are places or languages):
  --commit softmax    exclusive commitments (a softmax over slots, trained by cross-entropy)
  --detach_commit     the clash uses commitments without gradient: only the property loss moves them
  --route_gold        during training, the clash uses the gold one-hot relation as commitments (each
                      relation's contradictions train only its own slot); at test time, the
                      predicted commitments are used
  --value_norm r      every value has length r (no compensation by large values)
  --scale_lr          learning rate of the two score weights (needed with bounded values)

Round 3, subject binding (the alpha sweep showed that property slots clash with every passage that
states the same property for another subject):
  --subject_dim d     a subject vector per text; the clash is multiplied by s_q . s_d
  --subject_negs m    add m passages per query with the same relation and another subject to the
                      batch, as negatives (the passages a property clash must learn to ignore)
  --subject_loss w    an auxiliary contrastive loss on the subject vectors: texts about the same
                      subject (query, target, confounder) against the batch's other subjects

Objective: for each query, its contradiction must outscore every other candidate in the batch (the
batch's contradictions and confounders) under w_K K + w_cos cos (both weights learned; the cosine
encoder is frozen). Candidates with the same text as the target are masked out.

    python kg/train.py --data data --out kg/runs/prop_s0 --seed 0 --commit_loss 1
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import full_corpus, labels, query_triples    # noqa: E402
from model import SlotEncoder, cos_embed               # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="counterfact2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbone", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--n_slots", type=int, default=0, help="0: one slot per relation")
    ap.add_argument("--value_dim", type=int, default=8)
    ap.add_argument("--commit_loss", type=float, default=1.0, help="weight of the property BCE")
    ap.add_argument("--floor", type=float, default=0.0, help="hinge floor on mean commitment")
    ap.add_argument("--shuffle_labels", action="store_true")
    ap.add_argument("--commit", default="sigmoid", choices=["sigmoid", "softmax"])
    ap.add_argument("--detach_commit", action="store_true")
    ap.add_argument("--route_gold", action="store_true")
    ap.add_argument("--value_norm", type=float, default=0.0)
    ap.add_argument("--scale_lr", type=float, default=0.0, help="0: same as --head_lr (round 1)")
    ap.add_argument("--subject_dim", type=int, default=0)
    ap.add_argument("--subject_negs", type=int, default=0)
    ap.add_argument("--subject_loss", type=float, default=0.0)
    ap.add_argument("--subject_temp", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0, help="for tests: stop after this many steps")
    ap.add_argument("--cache_dir", default="cache")
    return ap.parse_args()


def main():
    args = parse()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    lab = labels(args.data, args.dataset)
    n_rel = len(lab["relations"])
    n = args.n_slots or n_rel
    if (args.commit_loss > 0 or args.route_gold) and n != n_rel:
        raise SystemExit("property supervision needs one slot per relation")
    corpus = full_corpus(args.data, args.dataset)
    tri = query_triples(args.data, args.dataset, "train")
    rel = [lab["queries"][q]["relation"] for q, _, _, _ in tri]
    rec_label = {lab["queries"][q]["record"]: lab["queries"][q]["relation"] for q, _, _, _ in tri}
    if args.shuffle_labels:      # per record (both queries of a pair keep one label), from another record
        recs = sorted({lab["queries"][q]["record"] for q, _, _, _ in tri})
        perm = recs[:]
        random.Random(1000 + args.seed).shuffle(perm)
        rec_rel = {lab["queries"][q]["record"]: lab["queries"][q]["relation"] for q, _, _, _ in tri}
        new = {r: rec_rel[p] for r, p in zip(recs, perm)}
        rel = [new[lab["queries"][q]["record"]] for q, _, _, _ in tri]
        rec_label = new
        print(f"shuffled labels: {sum(a == b for a, b in zip(rel, [lab['queries'][q]['relation'] for q, *_ in tri])) / len(rel):.1%} unchanged")

    # same-relation, other-subject negatives: training passages by their (true) relation
    P = lab["passages"]
    neg_pool = {}
    for p in corpus:
        if p.startswith("train-"):
            neg_pool.setdefault(P[p]["relation"], []).append(p)
    q_subj = [lab["queries"][q]["subject"] for q, _, _, _ in tri]
    q_true = [lab["queries"][q]["relation"] for q, _, _, _ in tri]

    def sample_negs(i, m):
        pool, out = neg_pool.get(q_true[i], []), []
        for _ in range(20 * m):
            if len(out) == m or not pool:
                break
            p = random.choice(pool)
            if P[p]["subject"] != q_subj[i] and p not in out:
                out.append(p)
        return out

    # frozen cosine embeddings: every train query and every corpus passage
    pids = list(corpus)
    ppos = {p: i for i, p in enumerate(pids)}
    Pc = cos_embed(args.cos_model, [corpus[p] for p in pids], args.cache_dir, dev=dev)
    Qc = cos_embed(args.cos_model, [t for _, t, _, _ in tri], args.cache_dir, dev=dev)

    model = SlotEncoder(args.backbone, n, args.value_dim, max_len=args.max_len, grad_ckpt=args.grad_ckpt,
                        extra=dict(arm_commit_loss=args.commit_loss, shuffled=args.shuffle_labels,
                                   supervised_slots=args.commit_loss > 0 or args.route_gold,
                                   relations=lab["relations"], commit=args.commit, value_norm=args.value_norm,
                                   detach_commit=args.detach_commit, route_gold=args.route_gold,
                                   subject_dim=args.subject_dim, subject_negs=args.subject_negs,
                                   subject_loss=args.subject_loss)).to(dev)
    enc_params = list(model.enc.parameters())
    scale = [model.log_w_cos, model.log_w_k]
    ids = {id(p) for p in enc_params + scale}
    head = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=enc_params, lr=args.lr), dict(params=head, lr=args.head_lr),
                             dict(params=scale, lr=args.scale_lr or args.head_lr, weight_decay=0.0)],
                            weight_decay=args.wd)
    steps_per_epoch = len(tri) // args.bs
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(           # linear warmup, then linear decay
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    log, step, t0 = [], 0, time.time()
    model.train()
    for ep in range(args.epochs):
        order = list(range(len(tri)))
        random.shuffle(order)
        for b0 in range(0, steps_per_epoch * args.bs, args.bs):
            if step >= total:
                break
            idx = order[b0:b0 + args.bs]
            B = len(idx)
            q_txt = [tri[i][1] for i in idx]
            c_ids = [tri[i][2] for i in idx] + [tri[i][3] for i in idx]       # targets, then confounders
            negs = [p for i in idx for p in sample_negs(i, args.subject_negs)] if args.subject_negs else []
            c_ids = c_ids + negs                                                # + other-subject negatives
            c_txt = [corpus[p] for p in c_ids]
            y = torch.tensor([rel[i] for i in idx], device=dev)
            yc = torch.cat([y, y, torch.tensor([rec_label[P[p]["record"]] for p in negs], dtype=torch.long,
                                               device=dev)])
            cos = (Qc[idx] @ Pc[[ppos[p] for p in c_ids]].T).to(dev)             # (B, C)
            bound = model.has_subject
            with torch.autocast(device_type=dev.split(":")[0], dtype=torch.bfloat16, enabled=amp):
                oq = model(model.tokenize(q_txt, dev), return_subject=bound)
                od = model(model.tokenize(c_txt, dev), return_subject=bound)
            aq, vq, ad, vd = oq[0].float(), oq[1].float(), od[0].float(), od[1].float()
            if args.route_gold:                    # the gold relation decides the slot
                cq, cd = F.one_hot(y, n).float(), F.one_hot(yc, n).float()
            elif args.detach_commit:
                cq, cd = aq.detach(), ad.detach()
            else:
                cq, cd = aq, ad
            K = (cq[:, None] * cd[None] * (vq[:, None] - vd[None]).pow(2).sum(-1)).mean(-1)
            l_sub = torch.zeros((), device=dev)
            if bound:                              # bind the clash to subjects
                sq, sd = oq[2].float(), od[2].float()
                sim = sq @ sd.T
                K = K * sim
                if args.subject_loss > 0:
                    subj_c = [P[p]["subject"] for p in c_ids]
                    pos = torch.tensor([[subj_c[j] == q_subj[i] for j in range(len(c_ids))] for i in idx],
                                       device=dev)
                    ls = args.subject_temp * sim
                    l_sub = (torch.logsumexp(ls, 1) - torch.logsumexp(ls.masked_fill(~pos, float("-inf")), 1)).mean()
            logits = model.log_w_cos.exp() * cos + model.log_w_k.exp() * K
            same = torch.tensor([[c_txt[j] == c_txt[i] and j != i for j in range(len(c_ids))] for i in range(B)],
                                device=dev)
            logits = logits.masked_fill(same, float("-inf"))
            l_con = F.cross_entropy(logits, torch.arange(B, device=dev))
            loss = l_con
            l_com = torch.zeros((), device=dev)
            if args.commit_loss > 0:
                yy = torch.cat([y, y, yc[2 * B:]])      # labels of targets, confounders, negatives
                acom = torch.cat([aq, ad])
                if args.commit == "softmax":
                    l_com = F.nll_loss(acom.clamp_min(1e-9).log(), torch.cat([y, yy]))
                else:
                    l_com = F.binary_cross_entropy(acom.clamp(1e-6, 1 - 1e-6), F.one_hot(torch.cat([y, yy]), n).float())
                loss = loss + args.commit_loss * l_com
            if args.subject_loss > 0:
                loss = loss + args.subject_loss * l_sub
            if args.floor > 0:
                loss = loss + F.relu(args.floor - torch.cat([aq, ad]).mean(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0 or step == 1:
                acc = (logits.argmax(1) == torch.arange(B, device=dev)).float().mean().item()
                r = dict(step=step, epoch=ep, contrastive=l_con.item(), commit=l_com.item(), subject=l_sub.item(),
                         batch_acc=acc,
                         w_cos=model.log_w_cos.exp().item(), w_k=model.log_w_k.exp().item(),
                         mean_commit=torch.cat([aq, ad]).mean().item(), sec=round(time.time() - t0))
                log.append(r)
                print(json.dumps(r), flush=True)
    out = os.path.join(args.out, "last")
    model.save(out)
    json.dump(dict(args=vars(args), steps=step, log=log), open(os.path.join(out, "train_log.json"), "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()

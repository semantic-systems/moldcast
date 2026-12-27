"""
nli_baseline.py - a cross-encoder reference on the symmetric benchmarks: an off-the-shelf NLI model
reads the passage and the query together and gives P(contradiction). No training on the benchmarks.

  pairwise    share of test queries whose target gets a higher P(contradiction) than its confounder
              (the NLI model alone, without cosine)
  ndcg10      the top --k passages by cosine, reranked by cos + alpha * P(contradiction), alpha
              chosen on dev by the same interval search as for the other systems
  test_only   the same with the test split's own passages as the corpus (same alpha)
  sec_per_1000_pairs   the cost of reading a pair at query time

This is not an indexable score: every query needs --k passes of the cross-encoder.

    python nli_baseline.py --data data --dataset vitaminc --out results/extra/nli_vitaminc.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cr"))
from cr_data import load_split                       # noqa: E402
from cr_eval import cached_cos, interval_search      # noqa: E402
from diagnose_ours import ndcg10, triples            # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="vitaminc")
    ap.add_argument("--nli", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--cos_model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--cache_dir", default="cr/cache")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


class NLI:
    def __init__(self, name, max_len, bs, dev):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
        ids = [int(i) for i, l in self.model.config.id2label.items() if "contradiction" in l.lower()]
        if len(ids) != 1:
            raise SystemExit(f"{name}: no single 'contradiction' label in {self.model.config.id2label}")
        self.c, self.max_len, self.bs, self.dev = ids[0], max_len, bs, dev
        self.pairs, self.sec = 0, 0.0

    @torch.no_grad()
    def __call__(self, premises, hypotheses):
        """P(contradiction) for each pair (premise = passage, hypothesis = query)."""
        order = sorted(range(len(premises)), key=lambda i: len(premises[i]) + len(hypotheses[i]))
        out = torch.zeros(len(premises))
        t0 = time.time()
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            b = self.tok([premises[i] for i in idx], [hypotheses[i] for i in idx], padding=True,
                         truncation=True, max_length=self.max_len, return_tensors="pt").to(self.dev)
            with torch.autocast(device_type=self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"):
                z = self.model(**b).logits
            out[torch.tensor(idx)] = z.float().softmax(-1)[:, self.c].cpu()
        self.sec += time.time() - t0
        self.pairs += len(premises)
        return out


def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nli = NLI(args.nli, args.max_len, args.bs, dev)

    def split(name, own_only=False):
        corpus, queries, qrels = load_split(args.data, args.dataset, name)
        qids = [q for q in qrels if q in queries]
        all_pids = list(corpus)
        C = cached_cos(args.cos_model, [corpus[p] for p in all_pids], args.max_len, args, dev, dev == "cuda").float()
        Q = cached_cos(args.cos_model, [queries[q] for q in qids], args.max_len, args, dev, dev == "cuda").float()
        keep = [i for i, p in enumerate(all_pids) if not own_only or p.startswith(name + "-")]
        pids = [all_pids[i] for i in keep]
        pos = {p: i for i, p in enumerate(pids)}
        tri = triples(qids, qrels, pos)
        cos, cand = (Q @ C[keep].T).topk(min(args.k, len(pids)), dim=1)
        ptext, qtext = [corpus[p] for p in pids], [queries[q] for q in qids]
        P = nli([ptext[j] for r in cand.tolist() for j in r],
                [qtext[i] for i in range(len(qids)) for _ in range(cand.size(1))]).view_as(cos)
        hit = cand == torch.tensor([t for _, t, _ in tri])[:, None]
        # a target outside the shortlist gets a column of its own that never wins (score -1e9)
        col = torch.where(hit.any(1), hit.float().argmax(1), torch.full((len(qids),), cand.size(1)))
        never = torch.full((len(qids), 1), -1e9)

        def f(alpha):
            S = torch.cat([cos + alpha * P, never], 1)
            return ndcg10(S, col) if S.size(1) >= 10 else float("nan")
        return f, tri, ptext, qtext, float(hit.any(1).float().mean())

    f_dev, *_ = split("dev")
    alpha, (dev_ndcg, _) = interval_search(f_dev)
    f_test, tri, ptext, qtext, recall = split("test")
    pt = nli([ptext[t] for _, t, _ in tri], [qtext[i] for i, _, _ in tri])
    pc = nli([ptext[c] for _, _, c in tri], [qtext[i] for i, _, _ in tri])
    f_own, *_ = split("test", own_only=True)
    res = dict(nli=args.nli, dataset=args.dataset, k=args.k, alpha=alpha, dev_ndcg10=dev_ndcg,
               ndcg10=f_test(alpha), test_only_ndcg10=f_own(alpha), pairwise=float((pt > pc).float().mean()),
               target_in_shortlist=recall, sec_per_1000_pairs=1000 * nli.sec / max(nli.pairs, 1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

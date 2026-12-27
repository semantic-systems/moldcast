"""
build_trex.py - a natural-text version of the symmetric benchmark, from T-REx (Elsahar et al., 2018),
in the release of the LAMA probe (Petroni et al., 2019): real Wikipedia sentences aligned to Wikidata
facts, with the subject's and the object's Wikidata identifiers and their surface forms in the text.

For each fact (s, p, o) of one of the benchmark's properties, one evidence sentence with exactly one
mention of the object is used:
  a   the Wikipedia sentence as written (it states o)
  b   the same sentence with the object mention replaced by the surface form of another object of the
      same property, seen in another T-REx sentence of that property (it states o')
  a', b'  back-translated paraphrases of a and b (English -> German -> English), kept only if they
      still contain the subject's and the object's surface forms
exactly the symmetric design of the CounterFact benchmark: query a' must retrieve b, with a as its
confounder, and b' must retrieve a, with b as its confounder.

With --typed (the default of `run_all.sh natural` for trex3), the replacement must have the same
surface shape as the original mention: number of words, commas ("Swindon" is not replaced by
"Anaheim, CA"), demonym or not ("Malaysia" is not replaced by "Finnish"), acronym or not.

Unlike CounterFact, the sentences are long, natural and often state several facts; the subject is
given by its Wikidata identifier (which the entity-binding experiments use as the subject's ID), and
its surface form varies. The relation list (slot order) is taken from the CounterFact benchmark, so
models trained there can be evaluated here without retraining.

    python build_trex.py --raw data/raw/lama --out data --name trex2      # on a GPU (back-translation)
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import pickle
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_counterfact import FUNCTIONAL, GROUP, norm    # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/lama", help="folder with LAMA's TREx/P*.jsonl (searched recursively)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--name", default="trex2")
    ap.add_argument("--relations_from", default="data/counterfact2_labels.json",
                    help="labels file whose relation list (slot order) to use")
    ap.add_argument("--max_per_relation", type=int, default=1500)
    ap.add_argument("--min_records", type=int, default=50)
    ap.add_argument("--max_words", type=int, default=45)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--dev_frac", type=float, default=0.1)
    ap.add_argument("--paraphraser", default="backtranslate", choices=["backtranslate", "test_stub"])
    ap.add_argument("--mt_fwd", default="Helsinki-NLP/opus-mt-en-de")
    ap.add_argument("--mt_bwd", default="Helsinki-NLP/opus-mt-de-en")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--typed", action="store_true", help="type-consistent replacements (same surface shape)")
    return ap.parse_args()


def h(x):
    return int(hashlib.md5(x.encode()).hexdigest()[:8], 16) / 16 ** 8


def load_facts(raw, relations):
    """one evidence sentence per fact: the object masked exactly once, the subject mentioned."""
    files = sorted(glob.glob(os.path.join(raw, "**", "P*.jsonl"), recursive=True))
    if not files:
        raise SystemExit(f"no P*.jsonl under {raw}: run  python download.py --lama  first")
    facts = []
    for f in files:
        pid_file = os.path.basename(f).split(".")[0]
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            pid = d.get("predicate_id", pid_file)
            if pid not in relations:
                continue
            for ev in d.get("evidences") or []:
                ms = norm(ev.get("masked_sentence", ""))
                sub_s = ev.get("sub_surface") or d.get("sub_label", "")
                obj_s = ev.get("obj_surface") or d.get("obj_label", "")
                if ms.count("[MASK]") != 1 or not sub_s or not obj_s:
                    continue
                if obj_s.lower() in ms.lower() or sub_s not in ms or len(ms.split()) > 45 * 2:
                    continue
                facts.append(dict(relation=pid, subject=str(d.get("sub_uri")), subject_label=d.get("sub_label", sub_s),
                                  sub_surface=sub_s, object=str(d.get("obj_uri")), obj_surface=obj_s, masked=ms))
                break
    return facts


DEMONYM = re.compile(r"(an|ian|ean|ese|ish|ic|i|ch|sh)$")


def shape(x):
    """a coarse type of a mention: words (1, 2, 3+), commas, demonym-like, acronym."""
    toks = x.split()
    acr = x.replace(".", "").isupper() and len(x) <= 8
    dem = len(toks) == 1 and not acr and bool(DEMONYM.search(x.lower())) and x[:1].isupper()
    return (min(len(toks), 3), x.count(","), dem, acr)


def fill(ms, x):
    s = ms.replace("[MASK]", x)
    return s if s.endswith((".", "!", "?")) else s + "."


def backtranslate(texts, args):
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ms = []
    for name in (args.mt_fwd, args.mt_bwd):
        m = MarianMTModel.from_pretrained(name).to(dev).eval()
        ms.append((MarianTokenizer.from_pretrained(name), m.half() if dev == "cuda" else m))

    def tr(xs, k):
        tok, m = ms[k]
        out = []
        for s in range(0, len(xs), args.bs):
            b = tok(xs[s:s + args.bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            with torch.no_grad():
                g = m.generate(**b, num_beams=4, max_new_tokens=256)
            out += tok.batch_decode(g, skip_special_tokens=True)
        return out
    return dict(zip(texts, tr(tr(texts, 0), 1)))


def stub(texts):
    """for tests only: a meaning-preserving rewrite."""
    return {t: "According to Wikipedia, " + t[0].lower() + t[1:] for t in texts}


def main():
    args = parse()
    rng = random.Random(args.seed)
    if os.path.exists(args.relations_from):
        relations = json.load(open(args.relations_from))["relations"]
    else:
        relations = list(FUNCTIONAL)
        print(f"{args.relations_from} not found: using the functional relations {relations}")
    facts = [f for f in load_facts(args.raw, set(relations)) if len(f["masked"].split()) <= args.max_words]
    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f["relation"]].append(f)
    # counterfactual objects: surface forms of other objects of the same property, seen in T-REx text
    surfaces = {p: sorted({(f["object"], f["obj_surface"]) for f in fs}) for p, fs in by_rel.items()}
    recs = []
    for p, fs in sorted(by_rel.items()):
        rng.shuffle(fs)
        for f in fs[:args.max_per_relation]:
            others = [(o, s) for o, s in surfaces[p] if o != f["object"] and s.lower() != f["obj_surface"].lower()
                      and s.lower() not in f["masked"].lower()
                      and (not args.typed or shape(s) == shape(f["obj_surface"]))]
            if not others:
                continue
            o2, s2 = rng.choice(others)
            recs.append(dict(f, new_object=o2, new_surface=s2, a=fill(f["masked"], f["obj_surface"]),
                             b=fill(f["masked"], s2)))
    print(f"{len(facts)} usable T-REx facts, {len(recs)} records over {len(by_rel)} relations")
    texts = sorted({t for r in recs for t in (r["a"], r["b"])})
    para = backtranslate(texts, args) if args.paraphraser == "backtranslate" else stub(texts)
    kept = []
    for r in recs:
        qa, qb = norm(para[r["a"]]), norm(para[r["b"]])
        ok = all(q and q.lower() != s.lower() and o.lower() in q.lower() and r["sub_surface"].lower() in q.lower()
                 for q, s, o in ((qa, r["a"], r["obj_surface"]), (qb, r["b"], r["new_surface"])))
        if ok:
            kept.append(dict(r, qa=qa, qb=qb))
    cnt = Counter(r["relation"] for r in kept)
    kept = [r for r in kept if cnt[r["relation"]] >= args.min_records]
    rel_idx = {p: i for i, p in enumerate(relations)}
    for r in kept:
        u = h(r["subject"])
        r["split"] = "test" if u < args.test_frac else "dev" if u < args.test_frac + args.dev_frac else "train"
    seen, final = set(), []
    for r in kept:
        ts = (r["a"], r["b"], r["qa"], r["qb"])
        if len(set(ts)) == 4 and not seen & set(ts):
            seen.update(ts)
            final.append(r)
    rng.shuffle(final)
    os.makedirs(args.out, exist_ok=True)
    labels = dict(relations=relations, groups={p: GROUP.get(p, "other") for p in relations},
                  heldout_templates=[], passages={}, queries={})
    stats = dict(name=args.name, source="T-REx (LAMA release)", relations=relations,
                 relation_counts={p: sum(r["relation"] == p for r in final) for p in relations},
                 settings=dict(paraphraser=args.paraphraser, max_words=args.max_words, typed=args.typed),
                 splits={}, examples=[])
    for split in ("train", "dev", "test"):
        rs = [r for r in final if r["split"] == split]
        corpus, queries, qrels, triples = {}, {}, {}, []
        for i, r in enumerate(rs):
            ia, ib, qa, qb = f"{split}-{i}-a", f"{split}-{i}-b", f"{split}-q{i}-a", f"{split}-q{i}-b"
            corpus[ia], corpus[ib] = {"text": r["a"]}, {"text": r["b"]}
            queries[qa], queries[qb] = r["qa"], r["qb"]
            qrels[qa], qrels[qb] = {ib: 1}, {ia: 1}
            triples += [(r["qa"], r["b"], r["a"]), (r["qb"], r["a"], r["b"])]
            base = dict(relation=rel_idx[r["relation"]], relation_id=r["relation"], subject=r["subject"],
                        subject_label=r["subject_label"], group=GROUP.get(r["relation"], "other"),
                        template=r["relation"], heldout_template=False, record=f"{split}-{i}")
            labels["passages"][ia] = dict(base, object=r["object"], object_str=r["obj_surface"])
            labels["passages"][ib] = dict(base, object=r["new_object"], object_str=r["new_surface"])
            labels["queries"][qa] = dict(base, object=r["object"], object_str=r["obj_surface"])
            labels["queries"][qb] = dict(base, object=r["new_object"], object_str=r["new_surface"])
        with open(os.path.join(args.out, f"{args.name}_{split}_retrieval_gpt4_final.pkl"), "wb") as f:
            pickle.dump(corpus, f)
            pickle.dump(queries, f)
            pickle.dump(qrels, f)
        if split in ("train", "dev"):
            with open(os.path.join(args.out, f"{args.name}_{split}_gpt4_final.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sent0", "sent1", "hard_neg"])
                w.writerows(triples)
        words = [len(r["a"].split()) for r in rs]
        stats["splits"][split] = dict(pairs=len(rs), queries=len(queries), corpus=len(corpus),
                                      heldout_template_pairs=0,
                                      mean_words=round(sum(words) / max(len(words), 1), 1),
                                      subject_name_differs_from_label=round(
                                          sum(r["sub_surface"] != r["subject_label"] for r in rs) / max(len(rs), 1), 3))
        stats["examples"] += [dict(split=split, relation=r["relation"], a=r["a"], b=r["b"], query_a=r["qa"],
                                   query_b=r["qb"]) for r in rs[:7]]
        print(f"{split}: {stats['splits'][split]}")
    json.dump(labels, open(os.path.join(args.out, f"{args.name}_labels.json"), "w"))
    json.dump(stats, open(os.path.join(args.out, f"{args.name}_stats.json"), "w"), indent=1)
    print(f"wrote {args.out}/{args.name}_* (examples in {args.name}_stats.json)")


if __name__ == "__main__":
    main()

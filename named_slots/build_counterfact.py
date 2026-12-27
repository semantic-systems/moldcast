"""
build_counterfact.py - a symmetric contradiction-retrieval benchmark with gold property labels,
from CounterFact (Meng et al., 2022).

Each CounterFact record states one Wikidata fact (subject, relation, object) and a counterfactual
object for it. For every record:
  corpus   a = "<prompt with subject> <true object>."   b = "<prompt with subject> <new object>."
  queries  a' = a paraphrase prompt + the true object   (target b, confounder a)
           b' = another paraphrase prompt + the new object   (target a, confounder b)
exactly the symmetric design of build_vitaminc.py: every passage is the target of one query and the
confounder of another, so no preference over passages alone can solve it.

Paraphrases are CounterFact's own paraphrase prompts, whose random prefix sentence is cut off (the
part before the sentence that names the subject); with --paraphraser backtranslate, the corpus
sentences are back-translated through German instead (as in build_vitaminc.py).

Splits are by subject (no test subject is seen in training). In addition, per relation with at
least three prompt templates, one template is held out: its records all go to the test split, so
commitment can be tested on sentence forms never seen in training (the "held-out template" subset).

Round 2 (the defaults): --relations functional keeps only relations with one true value per
subject (a different object is then a real contradiction), and --clean v2 also removes noise
prefixes that end without a full stop ("Category:...", quotation fragments). Every relation is
tagged with the type of its objects (place, language, organisation, other) for per-group reporting.
Round 1 is --relations all --clean v1 --name counterfact.

Output (SparseCL's file format, read by kg/data.py and by SparseCL's own scripts; <name> is
counterfact2 by default):
  data/<name>_{train,dev,test}_retrieval_gpt4_final.pkl   corpus, queries, qrels (3 pickles)
  data/<name>_{train,dev}_gpt4_final.csv                 training triples
  data/<name>_labels.json   relation (slot index), object, subject, template for every text
  data/<name>_stats.json    counts and examples

    python build_counterfact.py --raw data/raw/counterfact.json --out data
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import random
from collections import Counter, defaultdict


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/counterfact.json")
    ap.add_argument("--out", default="data")
    ap.add_argument("--min_records", type=int, default=100,
                    help="keep relations with at least this many usable records")
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--dev_frac", type=float, default=0.05)
    ap.add_argument("--heldout_max_share", type=float, default=0.3,
                    help="hold out a template only if it has at most this share of its relation")
    ap.add_argument("--paraphraser", default="counterfact", choices=["counterfact", "backtranslate"])
    ap.add_argument("--mt_fwd", default="Helsinki-NLP/opus-mt-en-de")
    ap.add_argument("--mt_bwd", default="Helsinki-NLP/opus-mt-de-en")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="counterfact2", help="dataset name (file prefix)")
    ap.add_argument("--relations", default="functional",
                    help="functional (one true value per subject), all, or a comma-separated list")
    ap.add_argument("--clean", default="v2", choices=["v1", "v2"])
    return ap.parse_args()


# Relations with (essentially) one true value per subject: a different object contradicts. Our
# judgment from Wikidata's definitions; excluded are multi-valued relations (twin city, languages
# spoken, occupation, genre, field of work, instrument, member of, position held, official language,
# work location, employer, language of work, position played, named after, developer) and relations
# whose values nest (P131 / P276: a city and its region are both true).
FUNCTIONAL = ["P17", "P19", "P20", "P27", "P30", "P36", "P103", "P127", "P140", "P159", "P176",
              "P364", "P449", "P495", "P641", "P740"]
# the type of a relation's objects (the hub analysis of round 1: slots organised by object type)
GROUP = {**{p: "place" for p in ("P17", "P19", "P20", "P27", "P30", "P36", "P131", "P159", "P190",
                                 "P276", "P495", "P740", "P937")},
         **{p: "language" for p in ("P37", "P103", "P364", "P407", "P1412")},
         **{p: "organisation" for p in ("P108", "P127", "P176", "P178", "P449", "P463")}}


def h(x):
    return int(hashlib.md5(x.encode()).hexdigest()[:8], 16) / 16 ** 8


def norm(t):
    return " ".join(t.split())


def sentence(prefix, obj):
    s = norm(prefix.rstrip() + " " + obj.strip())
    s = s[0].upper() + s[1:] if s else s
    return s if s.endswith((".", "!", "?")) else s + "."


def clean_paraphrase(p, subject, version="v2"):
    """CounterFact's paraphrase prompts start with a random text: keep the sentence that names the
    subject (from the last sentence end before it). v2 also cuts at quotation fragments, and, when
    what is left before the subject still looks like noise (a colon, a quotation mark, a bracket, or
    more than six words), starts at the subject."""
    i = p.find(subject)
    if i < 0:
        return None
    seps = (". ", "? ", "! ", "\n") + (('." ', '?" ', '!" ', ".\' ", "\" ") if version == "v2" else ())
    start = 0
    for sep in seps:
        j = p.rfind(sep, 0, i)
        if j >= 0:
            start = max(start, j + len(sep))
    if version == "v2":
        pre = p[start:i]
        if any(c in pre for c in ':"()[]|') or len(pre.split()) > 6:
            start = i
    out = norm(p[start:])
    return out if out else None


def obj(x):
    if isinstance(x, dict):
        return x.get("str", ""), str(x.get("id", x.get("str", "")))
    return str(x), str(x)


def records(raw, clean="v2"):
    out = []
    for r in raw:
        rw = r["requested_rewrite"]
        subj = rw["subject"]
        tmpl = rw["prompt"]
        (t_str, t_id), (n_str, n_id) = obj(rw["target_true"]), obj(rw["target_new"])
        if not subj or not t_str or not n_str or t_str == n_str or "{}" not in tmpl:
            continue
        paras = [clean_paraphrase(p, subj, clean) for p in r.get("paraphrase_prompts", [])]
        paras = [p for p in paras if p]
        out.append(dict(case=r.get("case_id", len(out)), subject=subj, relation=rw["relation_id"],
                        template=tmpl, true=t_str, true_id=t_id, new=n_str, new_id=n_id,
                        a=sentence(tmpl.format(subj), t_str), b=sentence(tmpl.format(subj), n_str),
                        paras=paras))
    return out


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
        for s in range(0, len(xs), 64):
            b = tok(xs[s:s + 64], return_tensors="pt", padding=True, truncation=True).to(dev)
            with torch.no_grad():
                g = m.generate(**b, num_beams=4, max_new_tokens=128)
            out += tok.batch_decode(g, skip_special_tokens=True)
        return out
    return dict(zip(texts, tr(tr(texts, 0), 1)))


def main():
    args = parse()
    raw = json.load(open(args.raw))
    recs = records(raw, args.clean)
    if args.relations == "functional":
        allowed = set(FUNCTIONAL)
    elif args.relations == "all":
        allowed = None
    else:
        allowed = set(args.relations.split(","))
    if allowed is not None:
        recs = [r for r in recs if r["relation"] in allowed]
        print(f"{len(recs)} records of the relations {sorted(allowed)}")
    print(f"{len(raw)} CounterFact records, {len(recs)} usable")
    bt = None
    if args.paraphraser == "backtranslate":
        bt = backtranslate(sorted({t for r in recs for t in (r["a"], r["b"])}), args)

    # queries a' and b'
    kept = []
    for r in recs:
        if bt is not None:
            qa, qb = bt[r["a"]], bt[r["b"]]
        else:
            if not r["paras"]:
                continue
            pa, pb = r["paras"][0], r["paras"][1 if len(r["paras"]) > 1 else 0]
            qa, qb = sentence(pa, r["true"]), sentence(pb, r["new"])
        ok = all(q and q.lower() != s.lower() and o.lower() in q.lower()
                 for q, s, o in ((qa, r["a"], r["true"]), (qb, r["b"], r["new"])))
        if ok:
            kept.append(dict(r, qa=qa, qb=qb))
    # relations: enough records; slot index = rank by frequency
    cnt = Counter(r["relation"] for r in kept)
    relations = [p for p, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0])) if c >= args.min_records]
    rel_idx = {p: i for i, p in enumerate(relations)}
    kept = [r for r in kept if r["relation"] in rel_idx]
    print(f"{len(kept)} records with paraphrases, {len(relations)} relations: {relations}")

    # held-out templates: one per relation with >= 3 templates
    by_rel = defaultdict(Counter)
    for r in kept:
        by_rel[r["relation"]][r["template"]] += 1
    heldout = set()
    for p, tc in by_rel.items():
        if len(tc) >= 3:
            total = sum(tc.values())
            for t in sorted(tc, key=h):
                if tc[t] <= args.heldout_max_share * total:
                    heldout.add(t)
                    break
    # splits by subject; held-out templates go to test; no test subject elsewhere
    for r in kept:
        u = h(r["subject"])
        r["split"] = ("test" if r["template"] in heldout or u < args.test_frac
                      else "dev" if u < args.test_frac + args.dev_frac else "train")
    test_subj = {r["subject"] for r in kept if r["split"] == "test"}
    dev_subj = {r["subject"] for r in kept if r["split"] == "dev"}
    kept = [r for r in kept if r["split"] == "test" or r["subject"] not in test_subj]
    kept = [r for r in kept if r["split"] != "train" or r["subject"] not in dev_subj]
    # each corpus sentence and each query once
    seen, final = set(), []
    for r in kept:
        texts = (r["a"], r["b"], r["qa"], r["qb"])
        if len(set(texts)) == 4 and not seen & set(texts):
            seen.update(texts)
            final.append(r)
    random.Random(args.seed).shuffle(final)

    os.makedirs(args.out, exist_ok=True)
    labels = dict(relations=relations, groups={p: GROUP.get(p, "other") for p in relations},
                  heldout_templates=sorted(heldout), passages={}, queries={})
    stats = dict(name=args.name, relations=relations, groups={p: GROUP.get(p, "other") for p in relations},
                 settings=dict(relations=args.relations, clean=args.clean, paraphraser=args.paraphraser), relation_counts={p: cnt[p] for p in relations},
                 heldout_templates=sorted(heldout), splits={}, examples=[])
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
                        group=GROUP.get(r["relation"], "other"),
                        template=r["template"], heldout_template=r["template"] in heldout, record=str(r["case"]))
            labels["passages"][ia] = dict(base, object=r["true_id"], object_str=r["true"])
            labels["passages"][ib] = dict(base, object=r["new_id"], object_str=r["new"])
            labels["queries"][qa] = dict(base, object=r["true_id"], object_str=r["true"])
            labels["queries"][qb] = dict(base, object=r["new_id"], object_str=r["new"])
        with open(os.path.join(args.out, f"{args.name}_{split}_retrieval_gpt4_final.pkl"), "wb") as f:
            pickle.dump(corpus, f)
            pickle.dump(queries, f)
            pickle.dump(qrels, f)
        if split in ("train", "dev"):
            with open(os.path.join(args.out, f"{args.name}_{split}_gpt4_final.csv"), "w", newline="",
                      encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sent0", "sent1", "hard_neg"])
                w.writerows(triples)
        stats["splits"][split] = dict(pairs=len(rs), queries=len(queries), corpus=len(corpus),
                                      heldout_template_pairs=sum(r["template"] in heldout for r in rs))
        stats["examples"] += [dict(split=split, relation=r["relation"], a=r["a"], b=r["b"],
                                   query_a=r["qa"], query_b=r["qb"]) for r in rs[:7]]
        print(f"{split}: {stats['splits'][split]}")
    json.dump(labels, open(os.path.join(args.out, f"{args.name}_labels.json"), "w"))
    json.dump(stats, open(os.path.join(args.out, f"{args.name}_stats.json"), "w"), indent=1)
    print(f"wrote {args.out}/{args.name}_* (examples in {args.name}_stats.json)")


if __name__ == "__main__":
    main()

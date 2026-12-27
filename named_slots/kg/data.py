"""data.py - reading the benchmark (SparseCL's file format plus the labels file)."""
import json
import os
import pickle

SPLITS = ("train", "dev", "test")


def _text(x):
    return x["text"] if isinstance(x, dict) else x


def read_split(data_dir, ds, split):
    """this split's own passages, its queries and qrels."""
    with open(os.path.join(data_dir, f"{ds}_{split}_retrieval_gpt4_final.pkl"), "rb") as f:
        corpus = pickle.load(f)
        queries = pickle.load(f)
        qrels = pickle.load(f)
    return {p: _text(t) for p, t in corpus.items()}, dict(queries), qrels


def full_corpus(data_dir, ds):
    """the corpus is the union of all splits, as in SparseCL's benchmarks."""
    out = {}
    for s in SPLITS:
        out.update(read_split(data_dir, ds, s)[0])
    return out


def labels(data_dir, ds):
    return json.load(open(os.path.join(data_dir, f"{ds}_labels.json")))


def confounder(qid):
    return qid.replace("-q", "-", 1)          # test-q7-a -> test-7-a: the sentence it paraphrases


def query_triples(data_dir, ds, split):
    """for every query: (qid, query text, target pid, confounder pid)."""
    _, queries, qrels = read_split(data_dir, ds, split)
    out = []
    for q, rel in qrels.items():
        (t,) = rel
        out.append((q, queries[q], t, confounder(q)))
    return out

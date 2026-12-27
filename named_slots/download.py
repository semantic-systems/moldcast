"""download.py - cache bge-base and fetch CounterFact into data/raw/counterfact.json (run on a
machine with internet access; setup.sh calls it). Compute nodes then need no internet.

CounterFact (Meng et al., 2022, the ROME paper) is taken from the Hugging Face hub (azhx/counterfact)
or, if that fails, from the ROME authors' URL. Either way it is written in the original JSON format:
a list of records with requested_rewrite = {prompt, subject, relation_id, target_true, target_new}
and paraphrase_prompts.
"""
import argparse
import json
import os
import urllib.request

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", default="data/raw/counterfact.json")
ap.add_argument("--models", nargs="*", default=["BAAI/bge-base-en-v1.5"])
ap.add_argument("--hub", default="azhx/counterfact")
ap.add_argument("--url", default="https://rome.baulab.info/data/dsets/counterfact.json")
ap.add_argument("--lama", action="store_true",
                help="also fetch LAMA's data (T-REx evidence sentences) into data/raw/lama, and cache the "
                     "OPUS-MT models for back-translation (the natural-text benchmark)")
ap.add_argument("--lama_url", default="https://dl.fbaipublicfiles.com/LAMA/data.zip")
args = ap.parse_args()

from transformers import AutoModel, AutoTokenizer   # noqa: E402
for name in args.models:
    AutoModel.from_pretrained(name)
    AutoTokenizer.from_pretrained(name)
    print("cached", name)


def as_dict(x):
    return json.loads(x) if isinstance(x, str) else x


def normalise(rows):
    out = []
    for r in rows:
        rw = as_dict(r["requested_rewrite"])
        if isinstance(rw, list):            # some mirrors store a list with one rewrite
            rw = rw[0]
        out.append(dict(case_id=r.get("case_id", len(out)), requested_rewrite=rw,
                        paraphrase_prompts=list(r.get("paraphrase_prompts") or [])))
    return out


os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
if os.path.exists(args.out):
    print("already there:", args.out)
else:
    rows = None
    try:
        from datasets import load_dataset
        rows = normalise(list(load_dataset(args.hub, split="train")))
        print(f"CounterFact from the hub ({args.hub}): {len(rows)} records")
    except Exception as e:                  # noqa: BLE001
        print(f"hub download failed ({e}); trying {args.url}")
    if rows is None:
        with urllib.request.urlopen(args.url) as f:
            rows = normalise(json.load(f))
        print(f"CounterFact from {args.url}: {len(rows)} records")
    r0 = rows[0]["requested_rewrite"]
    need = {"prompt", "subject", "relation_id", "target_true", "target_new"}
    if not need <= set(r0):
        raise SystemExit(f"unexpected CounterFact format: {sorted(r0)}")
    json.dump(rows, open(args.out, "w"))
    print("wrote", args.out)

if args.lama:
    import glob
    import zipfile
    dest = "data/raw/lama"
    if glob.glob(os.path.join(dest, "**", "P*.jsonl"), recursive=True):
        print("already there:", dest)
    else:
        os.makedirs(dest, exist_ok=True)
        z = os.path.join("data/raw", "lama_data.zip")
        if not os.path.exists(z):
            print("downloading", args.lama_url)
            urllib.request.urlretrieve(args.lama_url, z)
        with zipfile.ZipFile(z) as f:
            members = [m for m in f.namelist() if "TREx" in m]
            f.extractall(dest, members=members)
        print(f"extracted {len(members)} T-REx files into {dest}")
    from transformers import MarianMTModel, MarianTokenizer
    for name in ("Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"):
        MarianMTModel.from_pretrained(name)
        MarianTokenizer.from_pretrained(name)
        print("cached", name)

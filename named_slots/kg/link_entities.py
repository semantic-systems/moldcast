"""
link_entities.py - run a real entity linker (ReFinED, Ayoola et al., 2022) over every text that the
evaluation needs: all passages of the corpus and the dev and test queries. Runs in ReFinED's OWN
environment (refined_env/, Python 3.8: see run_acl.sh setup_linker), so it imports nothing of this
project and reads plain JSON.

The linker sees only the text. It is not told which entity is the subject, nor the gold identifiers.

    python kg/export_texts.py  --data data --dataset trex2 --out data/trex2_texts.json     (main env)
    python kg/link_entities.py --texts data/trex2_texts.json --out data/trex2_links.json   (linker env)

Output: {"meta": {...}, "links": {text id: [[QID, mention, start, score], ...] in text order}}
Finished texts are kept in <out>.partial.jsonl, so an interrupted job continues where it stopped.
"""
import argparse
import json
import os
import time


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="wikipedia_model")
    ap.add_argument("--entity_set", default="wikipedia", choices=["wikipedia", "wikidata"],
                    help="wikipedia (6M entities) covers T-REx, whose subjects come from Wikipedia; wikidata needs far more memory")
    ap.add_argument("--data_dir", default=None, help="ReFinED's files (default ~/.cache/refined)")
    ap.add_argument("--no_download", action="store_true", help="for compute nodes without internet")
    ap.add_argument("--download_only", action="store_true", help="fetch the files and stop (login node)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def rows(spans):
    out = []
    for s in spans:
        e = s.predicted_entity
        q = getattr(e, "wikidata_entity_id", None) if e is not None else None
        if q:
            c = s.entity_linking_model_confidence_score
            out.append([q, s.text, int(s.start), None if c is None else round(float(c), 4)])
    return sorted(out, key=lambda r: r[2])


def main():
    args = parse()
    from refined.inference.processor import Refined
    refined = Refined.from_pretrained(model_name=args.model, entity_set=args.entity_set, data_dir=args.data_dir,
                                      download_files=not args.no_download, use_precomputed_descriptions=True,
                                      device=args.device)
    if args.download_only:
        print(rows(refined.process_text("Ernest Blanc was a French opera singer.")))
        print("linker ready")
        return
    texts = json.load(open(args.texts))
    part = args.out + ".partial.jsonl"
    links = {}
    if os.path.exists(part):
        for line in open(part):
            try:
                k, v = json.loads(line)
            except ValueError:               # a line cut off when the job was killed
                continue
            links[k] = v
    todo = [k for k in texts if k not in links]
    print(f"{len(texts)} texts, {len(links)} already linked, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open(part, "a") as f:
        f.write("\n")                        # never continue on a cut-off line
        for i in range(0, len(todo), args.bs):
            ks = todo[i:i + args.bs]
            docs = refined.process_text_batch([texts[k] for k in ks], return_special_spans=False)
            assert len(docs) == len(ks), "the linker returned a different number of texts"
            for k, d in zip(ks, docs):
                links[k] = rows(d.spans or [])
                f.write(json.dumps([k, links[k]]) + "\n")
            f.flush()
            if (i // args.bs) % 20 == 0:
                print(f"{i + len(ks)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    meta = dict(linker="ReFinED", model=args.model, entity_set=args.entity_set, texts=len(texts),
                with_entity=sum(bool(links[k]) for k in texts))
    json.dump(dict(meta=meta, links={k: links[k] for k in texts}), open(args.out, "w"))
    print("saved", args.out, meta)


if __name__ == "__main__":
    main()

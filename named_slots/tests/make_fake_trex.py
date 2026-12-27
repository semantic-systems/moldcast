"""make_fake_trex.py - a fake LAMA/T-REx release (P*.jsonl with evidence sentences) for the smoke test."""
import json
import os
import random
import sys

out = sys.argv[1]
os.makedirs(os.path.join(out, "TREx"), exist_ok=True)
rng = random.Random(1)
REL = {"P27": (["france", "canada", "japan", "brazil", "kenya", "norway"],
               ["After the war, {} became a citizen of [MASK] and moved to the capital.",
                "{}, who held citizenship of [MASK], was a well known writer in the region."]),
       "P103": (["french", "english", "dutch", "italian", "polish", "swedish"],
                ["{} grew up speaking [MASK] at home before moving abroad.",
                 "The native language of {} was [MASK], although he later wrote in other languages."]),
       "P176": (["toyota", "honda", "nintendo", "sony", "fiat", "boeing"],
                ["The {} is a model that was produced by [MASK] for several years.",
                 "First shown in the spring, the {} was manufactured by [MASK] in two factories."])}
for p, (objs, tmpls) in REL.items():
    with open(os.path.join(out, "TREx", f"{p}.jsonl"), "w") as f:
        for i in range(120):
            sub = f"Person{1000 + i} Name{i % 7}"
            o = rng.choice(objs)
            ev = dict(sub_surface=sub, obj_surface=o, masked_sentence=rng.choice(tmpls).format(sub))
            f.write(json.dumps(dict(predicate_id=p, sub_uri=f"Q{p}{i}", sub_label=sub, obj_uri=f"Q_{o}",
                                    obj_label=o, evidences=[ev])) + "\n")
print("fake LAMA in", out)

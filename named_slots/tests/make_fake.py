"""make_fake.py - fake CounterFact records and a tiny random BERT, for the smoke test (no GPU, no
internet). Nothing here is meaningful: it only exercises the pipeline end to end."""
import json
import os
import random
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = random.Random(0)
REL = {
    "P103": (["The mother tongue of {} is", "{} is a native speaker of", "{} spoke the language",
              "The native language of {} is"], ["{}, a native", "{} grew up speaking"],
             ["French", "English", "Dutch", "Italian", "Polish", "Swedish"]),
    "P27": (["{} is a citizen of", "{} holds citizenship of", "{} has a passport from", "The nationality of {} is"],
            ["{} is a national of", "{}, who is a citizen of"],
            ["France", "Canada", "Japan", "Brazil", "Kenya", "Norway"]),
    "P176": (["{} is produced by", "{}, created by", "{} is a product of", "{}, developed by"],
             ["{} is made by", "The manufacturer of {} is"],
             ["Toyota", "Honda", "Nintendo", "Sony", "Fiat", "Boeing"]),
}
NOISE = ["The sky was grey that day.", "He went home late.", "Nobody knew the answer?", "It rained again!",
         "Category:Villages in Some County", 'I sang it and I walked out."']
rows = []
for i in range(600):
    rid = rng.choice(sorted(REL))
    tmpls, paras, objs = REL[rid]
    subj = f"Person{i} Name{rng.randint(0, 9)}"
    t, n = rng.sample(objs, 2)
    rows.append(dict(case_id=i, requested_rewrite=dict(
        prompt=rng.choice(tmpls), subject=subj, relation_id=rid,
        target_true=dict(str=t, id="Q" + t), target_new=dict(str=n, id="Q" + n)),
        paraphrase_prompts=[rng.choice(NOISE) + " " + p.format(subj) for p in paras]))
json.dump(rows, open(os.path.join(out, "counterfact.json"), "w"))

from transformers import BertConfig, BertModel   # noqa: E402
words = set()
for r in rows:
    for x in [r["requested_rewrite"]["prompt"], r["requested_rewrite"]["subject"],
              r["requested_rewrite"]["target_true"]["str"], r["requested_rewrite"]["target_new"]["str"]] + r["paraphrase_prompts"]:
        words.update(x.lower().replace("{}", " ").replace(".", " . ").replace(",", " , ")
                     .replace("?", " ? ").replace("!", " ! ").split())
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words) + [str(d) for d in range(10)]
tiny = os.path.join(out, "tiny_bert")
os.makedirs(tiny, exist_ok=True)
open(os.path.join(tiny, "vocab.txt"), "w").write("\n".join(vocab) + "\n")
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors   # noqa: E402
from transformers import PreTrainedTokenizerFast   # noqa: E402
tk = Tokenizer(models.WordPiece({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
tk.normalizer = normalizers.BertNormalizer(lowercase=True)
tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
                                                  special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                        sep_token="[SEP]", mask_token="[MASK]").save_pretrained(tiny)
BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128)).save_pretrained(tiny)
print("fake data and tiny model in", out)

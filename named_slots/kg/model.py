"""
model.py - MOLDCAST with one slot per KG property.

A trainable encoder (initialised from bge-base) describes a text by n slots: slot c has a
commitment a_c in (0, 1) (does the text state property c?) and a value v_c in R^k (what object?).
With property supervision, slot c is tied to relation c of the labels file by a loss on a.
Options (config): commit = "sigmoid" (round 1) or "softmax" (exclusive commitments); value_norm > 0
gives every value that length, so a weakly committed slot cannot win by a large value;
subject_dim > 0 adds a subject vector s (non-negative, unit length) and binds the clash to subjects:
  K(q, d) = (s_q . s_d) * 1/n sum_c a^q_c a^d_c ||v^q_c - v^d_c||^2
          = < k(q) (x) s_q , m(d) (x) s_d >      (outer products: still one inner product)

  clash      K(q, d) = 1/n sum_c a^q_c a^d_c ||v^q_c - v^d_c||^2
  score      F(q, d) = cos(q, d) + alpha K(q, d)          (cos from a frozen bge-base)
  one inner product
             K(q, d) = <k(q), m(d)>,  m(d) = [a^d |v^d|^2, a^d, a^d v^d],
                                       k(q) = 1/n [a^q, a^q |v^q|^2, -2 a^q v^q]
"""
import hashlib
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


class SlotEncoder(nn.Module):
    def __init__(self, backbone, n_slots, value_dim, width=256, n_mix=2, max_len=64,
                 pretrained=True, grad_ckpt=False, extra=None):
        super().__init__()
        self.config = dict(backbone=backbone, n_slots=n_slots, value_dim=value_dim, width=width,
                           n_mix=n_mix, max_len=max_len, **(extra or {}))
        self.tok = AutoTokenizer.from_pretrained(backbone)
        self.enc = (AutoModel.from_pretrained(backbone) if pretrained
                    else AutoModel.from_config(AutoConfig.from_pretrained(backbone)))
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        H, n, k, w = self.enc.config.hidden_size, n_slots, value_dim, width
        self.proj = nn.Linear(H, w)
        self.key = nn.Linear(H, w)
        self.slot_q = nn.Parameter(torch.randn(n, w) * 0.02)
        self.mix = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(),
                                               nn.Linear(2 * w, w)) for _ in range(n_mix))
        self.norm = nn.LayerNorm(w)
        self.Wa = nn.Parameter(torch.randn(n, w) * 0.02)
        self.ba = nn.Parameter(torch.zeros(n))
        self.Wv = nn.Parameter(torch.randn(n, w, k) / math.sqrt(w))
        self.bv = nn.Parameter(torch.zeros(n, k))
        # learned weights of the training score w_cos cos + w_K K (w_cos starts at 50: temperature 0.02)
        self.log_w_cos = nn.Parameter(torch.tensor(math.log(50.0)))
        self.log_w_k = nn.Parameter(torch.tensor(math.log(float(n))))
        ds = self.config.get("subject_dim") or 0
        if ds:                                  # subject binding: one more attention query
            self.subj_q = nn.Parameter(torch.randn(w) * 0.02)
            self.subj_norm = nn.LayerNorm(w)
            self.subj_out = nn.Linear(w, ds)

    @property
    def n(self):
        return self.config["n_slots"]

    def tokenize(self, texts, dev):
        return self.tok(texts, max_length=self.config["max_len"], padding=True, truncation=True,
                        return_tensors="pt").to(dev)

    def forward(self, batch, return_attn=False, return_subject=False):
        h = self.enc(**batch).last_hidden_state                              # (B, T, H)
        mask = batch["attention_mask"].bool()
        kh, ph = self.key(h), self.proj(h)
        sc = torch.einsum("btw,nw->bnt", kh, self.slot_q) / math.sqrt(self.slot_q.size(1))
        sc = sc.masked_fill(~mask[:, None, :], float("-inf"))
        attn = sc.float().softmax(-1).to(h.dtype)
        p = torch.einsum("bnt,btw->bnw", attn, ph) + self.slot_q
        for layer in self.mix:
            p = p + layer(p)
        p = self.norm(p)
        logits = torch.einsum("bnw,nw->bn", p, self.Wa) + self.ba
        # round 1: independent sigmoids; round 2: an exclusive softmax over slots
        a = logits.float().softmax(-1).to(logits.dtype) if self.config.get("commit") == "softmax" \
            else torch.sigmoid(logits)
        v = torch.einsum("bnw,nwk->bnk", p, self.Wv) + self.bv
        if self.config.get("value_norm"):         # bounded values: every value has this length
            v = F.normalize(v.float(), dim=-1).to(v.dtype) * self.config["value_norm"]
        out = (a, v) + ((attn,) if return_attn else ())
        if return_subject:
            out = out + (self.subject(kh, ph, mask),)
        return out

    @property
    def has_subject(self):
        return bool(self.config.get("subject_dim"))

    def subject(self, kh, ph, mask):
        """non-negative unit-length subject vector (B, ds), or None without subject binding."""
        if not self.has_subject:
            return None
        sc = torch.einsum("btw,w->bt", kh, self.subj_q) / math.sqrt(self.subj_q.size(0))
        sc = sc.masked_fill(~mask, float("-inf"))
        pooled = torch.einsum("bt,btw->bw", sc.float().softmax(-1).to(ph.dtype), ph) + self.subj_q
        z = F.softplus(self.subj_out(self.subj_norm(pooled)).float())
        return F.normalize(z + 1e-6, dim=-1)

    def k_scale(self):
        """the trained clash weight relative to the cosine weight: a natural unit for alpha."""
        return float((self.log_w_k - self.log_w_cos).detach().exp())

    @torch.no_grad()
    def encode(self, texts, bs=128, dev="cuda", amp=True, subject=False):
        """commitments (N, n) and values (N, n, k), float32 on the CPU; with subject=True also the
        subject vectors (N, ds), or None for a model without subject binding."""
        A, V, S = [], [], []
        for s in range(0, len(texts), bs):
            b = self.tokenize(texts[s:s + bs], dev)
            with torch.autocast(device_type=dev.split(":")[0], dtype=torch.bfloat16,
                                enabled=amp and dev.startswith("cuda")):
                out = self(b, return_subject=subject and self.has_subject)
            A.append(out[0].float().cpu())
            V.append(out[1].float().cpu())
            if subject and self.has_subject:
                S.append(out[2].float().cpu())
        res = (torch.cat(A), torch.cat(V))
        if subject:
            res = res + (torch.cat(S) if S else None,)
        return res

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        json.dump(self.config, open(os.path.join(path, "config.json"), "w"), indent=1)

    @classmethod
    def load(cls, path):
        cfg = json.load(open(os.path.join(path, "config.json")))
        base = {k: cfg[k] for k in ("backbone", "n_slots", "value_dim", "width", "n_mix", "max_len")}
        extra = {k: v for k, v in cfg.items() if k not in base}
        m = cls(**base, pretrained=False, extra=extra)
        m.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location="cpu"))
        return m


# ---------------------------------------------------------------- clash
def clash_per_slot(aq, vq, ad, vd, sq=None, sd=None):
    """aligned pairs: (N, n), (N, n, k) x2 [, subjects (N, ds) x2] -> (N, n), the unnormalised
    per-slot clash terms (times the subject similarity, with subject binding)."""
    k = aq * ad * (vq - vd).pow(2).sum(-1)
    return k if sq is None else k * (sq * sd).sum(-1, keepdim=True)


def clash_matrix(aq, vq, ad, vd, sq=None, sd=None):
    """all pairs: (Nq, n), (Nq, n, k), (Nd, n), (Nd, n, k) -> (Nq, Nd), the clash K (with 1/n)."""
    d = (vq[:, None] - vd[None]).pow(2).sum(-1)                              # (Nq, Nd, n)
    K = (aq[:, None] * ad[None] * d).mean(-1)
    return K if sq is None else K * (sq @ sd.T)


def _bind(x, s):
    return x if s is None else (x[:, :, None] * s[:, None, :]).flatten(1)


def stored_vec(a, v, s=None):
    return _bind(torch.cat([a * v.pow(2).sum(-1), a, (a[..., None] * v).flatten(1)], 1), s)


def query_vec(a, v, s=None):
    n = a.size(1)
    return _bind(torch.cat([a, a * v.pow(2).sum(-1), -2 * (a[..., None] * v).flatten(1)], 1) / n, s)


# ---------------------------------------------------------------- frozen cosine encoder
@torch.no_grad()
def cos_embed(model_name, texts, cache_dir="cache", bs=256, max_len=128, dev="cuda"):
    """normalised CLS embeddings of the frozen bge-base, cached on disk by content."""
    key = hashlib.md5((model_name + str(max_len) + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"cos_{key}.pt")
    if os.path.exists(path):
        return torch.load(path)
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).to(dev).eval()
    out = []
    for s in range(0, len(texts), bs):
        b = tok(texts[s:s + bs], max_length=max_len, padding=True, truncation=True,
                return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev.split(":")[0], dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h = enc(**b).last_hidden_state[:, 0]
        out.append(F.normalize(h.float(), dim=-1).cpu())
    E = torch.cat(out)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"        # atomic: parallel jobs share the cache
    torch.save(E, tmp)
    os.replace(tmp, path)
    return E

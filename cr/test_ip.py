"""test_ip.py - unit tests of the plain-inner-product baseline (python cr/test_ip.py tiny_encoder):
its score is the inner product of its stored and query vectors, it stores as many numbers as the
clash, and the default model is unchanged by the new option."""
import sys

import torch

from cr_model import SlotEncoder

texts = ["A1 B2 C3 D4", "A1 B2 C3 D1", "E2 F3 A4", "B1 B2 B3 B4 C1"]
size = {}
for score in ("clash", "ip"):
    torch.manual_seed(0)
    m = SlotEncoder(sys.argv[1], n_slots=16, value_dim=8, d_model=32, n_heads=2, n_mix=1, gate_dim=0,
                    score=score).eval()
    with torch.no_grad():
        a, v = m(m.tokenize(texts, "cpu"))
        K = m.clash(a, v, a, v)
        sv = m.encode(texts, device="cpu", amp=False, side="stored")
        qv = m.encode(texts, device="cpu", amp=False, side="query")
    assert torch.allclose(K, qv @ sv.T, atol=1e-5)
    assert torch.allclose(m.clash_per_slot(a, v, a, v).sum(1) / 16, K.diagonal(), atol=1e-5)
    size[score] = sv.size(1)
    zero_diag = float(K.diagonal().abs().max()) < 1e-5
    assert zero_diag == (score == "clash"), "only the clash is 0 between a text and itself"
assert size["clash"] == size["ip"] == 160, size
assert SlotEncoder(sys.argv[1], gate_dim=0).config["score"] == "clash"
print("ok: plain inner product = <query, stored>, 160 numbers like the clash; the default is unchanged")

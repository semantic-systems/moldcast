"""test_linked_gate.py - the gates on a hand-made example, and the bound score as one inner product."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kg"))
from linked_gate import Gates                              # noqa: E402
from model import clash_matrix, query_vec, stored_vec      # noqa: E402

lab = dict(queries={"q": dict(subject="Q1")}, passages={p: dict(subject=s) for p, s in
                                                       (("same", "Q1"), ("missed", "Q1"), ("other", "Q2"), ("empty", "Q1"))})
E = lambda *q: [[x, "", i, 1.0] for i, x in enumerate(q)]
links = dict(q=E("Q1", "Q9"), same=E("Q1", "Q8"), missed=E("Q7", "Q9"), other=E("Q2", "Q3"), empty=[])
G, P = Gates(lab, links), ["same", "missed", "other", "empty"]
want = dict(oracle=[1, 1, 0, 1], linked_any=[1, 1, 0, 0], linked_soft=[.5, .5, 0, 0], linked_first=[1, 0, 0, 0],
            linked_subject=[1, 0, 0, 0])
for g, w in want.items():
    got = G.matrix(g, ["q"], P)[0]
    assert torch.allclose(got, torch.tensor(w, dtype=torch.float), atol=1e-6), (g, got)

# K(q, d) <s_q, s_d> = <k(q) (x) s_q, m(d) (x) s_d>: linked_soft is still a single inner product
torch.manual_seed(0)
aq, ad, vq, vd = torch.rand(3, 4), torch.rand(5, 4), torch.randn(3, 4, 8), torch.randn(5, 4, 8)
unit = lambda x: x / x.norm(dim=1, keepdim=True)
sq, sd = unit((torch.rand(3, 6) > .4).float() + 1e-9), unit((torch.rand(5, 6) > .4).float() + 1e-9)
assert torch.allclose(clash_matrix(aq, vq, ad, vd) * (sq @ sd.T), query_vec(aq, vq, sq) @ stored_vec(ad, vd, sd).T, atol=1e-5)
print("linked gates: ok")

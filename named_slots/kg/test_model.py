"""test_model.py - unit tests of the clash and its inner-product form (no model weights needed)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import clash_matrix, clash_per_slot, query_vec, stored_vec   # noqa: E402


def test():
    g = torch.Generator().manual_seed(0)
    n, k = 7, 5
    aq, vq = torch.rand(9, n, generator=g), torch.randn(9, n, k, generator=g)
    ad, vd = torch.rand(11, n, generator=g), torch.randn(11, n, k, generator=g)
    K = clash_matrix(aq, vq, ad, vd)
    ip = query_vec(aq, vq) @ stored_vec(ad, vd).T
    assert torch.allclose(K, ip, atol=1e-4), "inner product != clash"
    assert stored_vec(ad, vd).size(1) == n * (k + 2)
    assert torch.allclose(clash_matrix(aq, vq, aq, vq).diagonal(), torch.zeros(9), atol=1e-5), "K(x, x) != 0"
    per = clash_per_slot(aq[:9], vq[:9], ad[:9], vd[:9])
    assert torch.allclose(per.sum(1) / n, K[torch.arange(9), torch.arange(9)], atol=1e-5)
    # subject binding: still one inner product
    sq, sd = torch.rand(9, 4, generator=g), torch.rand(11, 4, generator=g)
    sq, sd = sq / sq.norm(dim=1, keepdim=True), sd / sd.norm(dim=1, keepdim=True)
    Kb = clash_matrix(aq, vq, ad, vd, sq, sd)
    ipb = query_vec(aq, vq, sq) @ stored_vec(ad, vd, sd).T
    assert torch.allclose(Kb, ipb, atol=1e-4), "bound inner product != bound clash"
    perb = clash_per_slot(aq[:9], vq[:9], ad[:9], vd[:9], sq[:9], sd[:9])
    assert torch.allclose(perb.sum(1) / n, Kb[torch.arange(9), torch.arange(9)], atol=1e-5)
    print("model tests passed")


if __name__ == "__main__":
    test()

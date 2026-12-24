"""The KLOD node of archive/weightsmith/entry.py is relic's own loss, on the layout Weightsmith feeds it."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from relic.adapter_vnext import klod_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weightsmith"))
from entry import KLOD  # noqa: E402

PAD, ASSISTANT, NEWLINE = 0, 1, 2


def test_klod_node_matches_relic():
    # prompt, "assistant", newline, answer, newline; the second row is padded
    rows = [
        [5, 6, 1, 7, ASSISTANT, NEWLINE, 8, 9, 4, NEWLINE],
        [6, ASSISTANT, NEWLINE, 8, 4, NEWLINE],
    ]
    width = max(map(len, rows))
    full = torch.tensor([r + [PAD] * (width - len(r)) for r in rows])
    mask = (full != PAD).long()
    labels = full.clone()
    for i, start in enumerate((6, 3)):
        labels[i, :start] = -100
    labels[mask == 0] = -100
    torch.manual_seed(0)
    logits = torch.randn(2, width, 12, requires_grad=True)
    base = torch.randn(2, width, 12)
    want, _ = klod_loss(
        logits,
        base,
        labels,
        mask,
        alpha=0.99,
        target_loss="hinge_first_ce_tail",
    )
    (want_grad,) = torch.autograd.grad(want, logits)

    scope = {"torch": torch, "nn": nn, "F": F}
    exec(KLOD, scope)
    node = scope["Klod"](0.99, ASSISTANT, NEWLINE, PAD)
    # Weightsmith's chat rows leave out the longest row's last token
    x = full[:, :-1].clone()
    x[1, len(rows[1]) - 1] = PAD
    got = node(logits[:, :-1], base[:, :-1], x)
    (got_grad,) = torch.autograd.grad(got, logits)
    assert torch.allclose(got, want)
    assert torch.allclose(got_grad, want_grad, atol=1e-6)
    assert torch.isfinite(got_grad).all()

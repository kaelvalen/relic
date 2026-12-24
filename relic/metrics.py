"""Readings shared by the ledger and the evaluations."""

from __future__ import annotations

import re

import torch


def word_hit(resp, token):
    """Whether `token` stands in the answer between non-alphanumeric characters, in any case
    ("male" is not in "female")."""
    pattern = rf"(?<![^\W_]){re.escape(token)}(?![^\W_])"
    return re.search(pattern, resp, flags=re.IGNORECASE) is not None


def sym_kl(x: torch.Tensor, y: torch.Tensor) -> float:
    """Symmetric KL between the next-token distributions of two logit vectors.

    Computed from log-probabilities: a probability that underflows to 0 would make the
    ratio form NaN, and a NaN compares False against the canary limit.
    """
    lx, ly = torch.log_softmax(x, -1), torch.log_softmax(y, -1)
    return float((lx.exp() * (lx - ly)).sum() + (ly.exp() * (ly - lx)).sum())

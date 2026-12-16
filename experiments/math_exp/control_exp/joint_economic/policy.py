"""One ranking of wait and all bids. The live bid restricts the feasible suffix."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..end_to_end import bellman

CFG = json.loads(Path(__file__).with_name("config.json").read_text())
OUT = Path(CFG["out"])
UNIT = 1_000_000_000


def menu(level):
    m = CFG["levels"][level]
    all_bids = bellman.parameters(5)[1]
    bids = all_bids[all_bids <= m]
    if level in ("M3", "M4", "M5"):
        expected, frozen = bellman.parameters(int(level[-1]))
        assert m == expected
        np.testing.assert_array_equal(bids, frozen)
    return m, bids


def temperature(step, total):
    start, end = CFG["temperature"]
    return start + (end - start) * (step - 1) / (total - 1)


class Policy(nn.Module):
    """The solver's G(q) has the same ranking for all admissible lower bounds p."""

    def __init__(self, count):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13 + 64, 48), nn.SiLU(), nn.Linear(48, count + 1))
        self.slot = nn.Parameter(torch.zeros(5, count + 1))

    def forward(self, fee, cell, band, step, weights=None):
        # fee in gwei/gas, exact ID decomposed into its two ordinal coordinates.
        x = torch.stack(
            (torch.log(fee * 10) / 2, fee, (cell // 4 - 31.5) / 32, (cell % 4 - 1.5) / 2), dim=-1
        )
        if weights is None:
            weights = x.new_zeros((*fee.shape, 64))
        features = torch.cat(
            (x, F.one_hot(band, 4), F.one_hot(step, 5), (weights * 64).log1p()), -1
        )
        raw = self.net(features) + self.slot[step]
        return 12 * torch.tanh(raw / 12)


def suffix_mean(logits, costs, temp, hard=False):
    """Masked expectations for inactive (0) and each live bid (1..Q) in O(Q).

    A suffix is the softmax restricted to q>=p. Index 0 additionally permits
    waiting. Bounded logits keep the exponential and every denominator finite.
    """
    if hard:
        # cummax returns the most recent tie, i.e. the cheapest admissible bid.
        idx = logits.flip(-1).cummax(-1).indices.flip(-1)
        return costs.gather(-1, logits.size(-1) - 1 - idx)
    mass = (logits / temp).flip(-1).exp()
    return ((mass * costs.flip(-1)).cumsum(-1) / mass.cumsum(-1)).flip(-1)


def paths(logits, tips):
    """One deterministic offer at each visited parent on the surviving branch."""
    lower = torch.zeros(len(logits), dtype=torch.long)
    columns = torch.arange(logits.shape[-1])
    plan = []
    for row in logits.unbind(1):
        lower = row.masked_fill(columns < lower[:, None], -torch.inf).argmax(-1)
        plan.append(lower)
    return np.r_[-1, tips][torch.stack(plan, 1).numpy()]


def chronological(logits, fees, bids, hazards, penalty, temp, hard=False):
    """Integrate actual successor contexts and the conditional first-hit law.

    The hidden accounting index is the first submit landmark. If a pending
    order survives, both its landmark and its new lower bound are retained.
    """
    n, horizon = fees.shape
    inactive = fees.new_full((n,), penalty)
    active = fees.new_full((n, horizon, len(bids)), penalty)
    for t in reversed(range(horizon)):
        pi = hazards[:, t, : t + 1]
        price = fees[:, t, None, None] + bids
        g = pi * price + (1 - pi) * active
        wait_or_enter = torch.cat((inactive[:, None], g[:, t]), -1)
        inactive = suffix_mean(logits[:, t], wait_or_enter, temp, hard)[:, 0]
        if t:
            scores = logits[:, t, None, 1:].expand(-1, t, -1)
            active = suffix_mean(scores, g[:, :t], temp, hard)
    return inactive

import numpy as np
import pytest
import torch

from experiments.math_exp.control_exp.joint_economic import data, kernel, policy, reference
from experiments.math_exp.control_exp.joint_economic.replay import Evaluator


def test_exact_two_step_conditioning_and_both_terminals():
    fixture = reference.fixture()
    transition = dict(
        prob=np.array([[[0.0, 0.5], [0.5, 0]], [[0, 0], [0, 1]]]),
        used=np.array([0, 50_000]),
        limit=np.array([100_000] * 2),
    )
    curve = dict(features=["log_q"], beta=[0, 1], center=[0], scale=[1])
    law = kernel.Law(transition, np.array([0, 1]), 19, curve, torch.float64)
    prices = np.array([[16] * 5, [16] * 4 + [14], [24] * 5])
    state = np.array([[0] * 5, [0] * 4 + [1], [1] * 5])
    scores = kernel.tables(law, 0, prices, state) * policy.UNIT
    # Keep zero on target, raise to one on the empty branch.
    child0, child1 = 16 / 4 + 19 * 3 / 4, 15 * 2 / 3 + 19 / 3
    expected = [
        (child0 + child1) / 2,
        16 / 4 + child0 / 4 + child1 / 2,
        17 / 3 + (17 / 3 + 38 / 3) / 6 + child1 / 2,
    ]
    np.testing.assert_allclose(scores[0, 3], expected, atol=1e-12)
    wrong = 16 / 4 + 0.75 * (child0 + child1) / 2
    assert abs(expected[1] - wrong) > 0.2
    np.testing.assert_allclose(
        scores[0, 3], [fixture[k] for k in ("wait", "send_zero", "send_one")]
    )
    np.testing.assert_array_equal(policy.paths(-scores, [0, 1]), fixture["bids"])
    missed = torch.zeros(1, 2, 2, 2)
    for sign in (-1, 1):
        logits = torch.tensor([[[sign, 0, -1], [sign, 0, -1]]], dtype=torch.float32)
        value = policy.chronological(
            logits, torch.ones(1, 2), torch.tensor([0, 1]), missed, 19, 1, True
        )
        assert value.item() == 19


def test_soft_policy_masks_and_pending_continuation():
    logits = torch.tensor([[2.0, -3.0, 3.0, 1.0]], requires_grad=True)
    costs = torch.tensor([[5.0, 8.0, 12.0, 16.0]])
    out = policy.suffix_mean(logits, costs, 0.4)
    for i in range(4):
        expected = ((logits[:, i:] / 0.4).softmax(-1) * costs[:, i:]).sum()
        torch.testing.assert_close(out[0, i], expected)
    out[0, 2].backward()
    assert logits.grad[0, :2].abs().sum() == 0 < logits.grad[0, 2:].abs().sum()
    # Offered q=1 costs 11 now. If missed, q cannot go down to 0.
    z = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 2.0, 1.0]]])
    fee = torch.tensor([[10.0, 6.0]])
    pi = torch.tensor([[[[0.25, 0.5], [0.0, 0.0]], [[0.25, 0.75], [0.5, 0.5]]]])
    bids = torch.tensor([0, 1])
    hard = policy.chronological(z, fee, bids, pi, 20, 1, True)
    assert hard.item() == 0.5 * 11 + 0.5 * (0.75 * 7 + 0.25 * 20)
    # First submit at t=1 must use fresh hazard even after a wait.
    z[0, 0, 0], z[0, 1, 0] = 4.0, 0.0
    assert policy.chronological(z, fee, bids, pi, 20, 1, True).item() == 13
    # Enumerate the legal suffixes independently, including never submit.
    z.requires_grad_()
    late = z[0, 1].softmax(0)
    wait = late @ torch.tensor([20.0, 13.0, 13.5])
    pending = z[0, 1, 1:].softmax(0) @ torch.tensor([16.5, 10.25])
    manual = z[0, 0].softmax(0) @ torch.stack((wait, 0.25 * 10 + 0.75 * pending, hard[0]))
    torch.testing.assert_close(policy.chronological(z, fee, bids, pi, 20, 1)[0], manual)


def test_d_actual_tcn_update_gradients_and_causal_logits():
    torch.manual_seed(43)
    d = data.load("train", stride=3000)
    m, tips = policy.menu("M4")
    net = policy.Policy(len(tips))
    encoder = data.encoder()
    before = encoder.input.weight.detach().clone()
    opt = torch.optim.Adam(encoder.parameters(), lr=policy.CFG["encoder_lr"])
    features = data.continuous(encoder, d["history"], d["static"])
    torch.testing.assert_close(features, torch.tensor(d["weights"]), atol=1e-6, rtol=0)
    fee = torch.tensor(d["fees"] / policy.UNIT, dtype=torch.float32)
    cells = torch.tensor(d["states"], dtype=torch.long)
    bands = torch.tensor(d["bands"])[:, None].expand_as(cells)
    steps = torch.arange(5).expand_as(cells)
    z = net(fee, cells, bands, steps, features)
    h = torch.tensor(Evaluator(d["origins"]).hazards(tips))
    cost = policy.chronological(z, fee, torch.tensor(tips / policy.UNIT), h, m / policy.UNIT, 1)
    cost.mean().backward()
    for module in (encoder, net):
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1, error_if_nonfinite=True)
        assert norm > 0
    opt.step()
    assert not torch.equal(before, encoder.input.weight)
    changed = data.continuous(encoder, d["history"], d["static"])
    assert not torch.equal(changed, features)
    altered = features.detach().clone()
    altered[:, 2:] = 0
    fee[:, 2:] *= 10
    cells[:, 2:] = 255
    torch.testing.assert_close(
        net(fee, cells, bands, steps, altered)[:, :2], z[:, :2], atol=0, rtol=0
    )


@pytest.mark.parametrize("bands", [1, 2])
def test_neural_policy_two_step_without_action_labels(bands):
    # Same fixture as reference.fixture, one fixture unit = 0.01 gwei.
    torch.manual_seed(43)
    net = policy.Policy(2).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.006)
    money = 10_000_000
    transition = dict(
        prob=np.array([[[0.0, 0.5], [0.5, 0]], [[0, 0], [0, 1.0]]]),
        used=np.array([0, 50_000]),
        limit=np.array([100_000] * 2),
    )
    curve = dict(features=["log_q"], beta=[0, np.log(2) / np.log1p(money)], center=[0], scale=[1])
    law = kernel.Law(transition, np.array([0, money]), 19 * money, curve, torch.float64)
    prices = np.array([14, 16, 21, 24]) * money
    root = np.array([16, 24]) * money
    last = law.scores(prices)
    late = kernel.features(prices, np.array([[0], [1]]), 0, 4, torch.float64)
    early = kernel.features(root, np.array([[0], [1]]), 0, 3, torch.float64)
    # Two synthetic origin-price bands at 0.19 gwei, both sharing the same law.
    # The reachable child prices remain in the band of the corresponding root.
    late[2][:, 2:] = bands - 1
    early[2][:, 1:] = bands - 1
    for _ in range(400):
        opt.zero_grad()
        child = policy.suffix_mean(net(*late), last, 0.7)
        g = law.scores(root, prices, child)
        value = policy.suffix_mean(net(*early), g, 0.7)
        (value[0, 0, 0] + value[1, 1, 0]).backward()
        opt.step()
    z = net(*late)
    u = policy.suffix_mean(z, last, 1, True)
    hard = policy.suffix_mean(net(*early), law.scores(root, prices, u), 1, True)
    optimum = torch.tensor(reference.fixture()["send_zero"], dtype=torch.double)
    print(
        "Toy bands, hard costs in fixture units:",
        bands,
        hard[0, 0, 0].item() * 100,
        hard[1, 1, 0].item() * 100,
    )
    torch.testing.assert_close(hard[0, 0, 0] * 100, optimum)
    assert hard[1, 1, 0].item() == 0.19
    assert z[0, 1, 1:].argmax() == 0 and z[1, 0, 1:].argmax() == 1

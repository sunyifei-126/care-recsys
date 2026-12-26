import math

import pytest
import torch

from care_recsys import CARE, Options
from care_recsys.calibration import divergences, posterior, utilities

SCORES = torch.tensor([[0.8, 0.5, 0.3], [0.9, 0.3, 0.6], [0.7, 0.8, 0.1]])


def test_boundaries_and_strict_support():
    c = CARE(2)
    result = c.predict(torch.tensor([[0.5, 0.2, 0.9], [0.5, 0.8, 0.1]]), draw=0)
    assert result.indices == [0]
    assert result.sizes == [2, 2]
    assert result.support == [1.0]
    c.discard()
    c = CARE(3)
    assert c.predict(SCORES, draw=0).indices == [0, 1]
    c.discard()
    assert c.predict(SCORES, draw=0.8).indices == [0]


def test_weights_and_threshold_update_from_original_sets():
    c = CARE(2, Options(rho=0.1, eta=math.log(2)))
    scores = torch.tensor([[0.9, 0.4], [0.7, 0.8]])
    before = c.predict(scores, draw=0)
    assert before.indices == [0]
    scores.zero_()  # Simulate an upstream model reusing its output buffer.
    c.observe(1)
    assert c.weights.tolist() == pytest.approx([2 / 3, 1 / 3])
    assert c.thresholds.tolist() == pytest.approx([0.41, 0.51])
    assert c.risks.tolist() == [[1, 0]]


@pytest.mark.parametrize(
    ("utility", "gain"), [("recall", 1), ("mrr", 0.5), ("ndcg", 1 / math.log2(3))]
)
def test_one_positive_and_ties(utility, gain):
    c = CARE(2, Options(utility=utility))
    r = c.predict(torch.tensor([[0.7, 0.7], [0.8, 0.8]]))
    c.observe(1)
    assert r.indices == [0, 1]
    assert utilities(r.indices, 1)[utility] == pytest.approx(gain)
    assert c.risks[0].tolist() == pytest.approx([1 - gain, 1 - gain])
    assert utilities([], 1)[utility] == 0


def test_shift_formula_scalar_reference():
    loss = torch.tensor(
        [[0.2, 0.5, 0.1], [0.8, 0.2, 0.6], [0.3, 0.4, 0.7]], dtype=torch.float64
    )
    eps = 1e-5
    ldd, concept = divergences(loss, eps)
    x = loss.tolist()
    for t, row in enumerate(x):
        for i in range(3):
            delta = max(
                abs(math.log(abs((x[-1][i] - x[-1][j]) / (row[i] - row[j] + eps)) + eps))
                for j in range(3)
                if i != j
            )
            ratio = (row[i] + x[-1][i] + eps) / (min(row) + min(x[-1]) + eps)
            assert ldd[t, i].item() == pytest.approx(delta)
            assert concept[t, i].item() == pytest.approx(math.log(ratio))


@pytest.mark.parametrize("mode", ["both", "ldd", "concept"])
def test_posterior_respects_each_previous_start(mode):
    x = torch.tensor([[0.0, 0.25], [0.7, 0.4], [0.6, 0.6]], dtype=torch.float64)
    opt = Options(detector=mode, eps=0.25)
    post = posterior(x, torch.tensor([1, 2]), opt)
    assert post[0, 0] == 0 and post[-1, 1] == 1
    assert torch.isfinite(post).all()
    assert post.sum(0).tolist() == pytest.approx([1, 1])
    a, b = divergences(x, opt.eps)
    d = {"both": a + b, "concept": b, "ldd": a}[mode]
    assert (post[1, 0] / post[2, 0]).item() == pytest.approx(
        math.exp(-opt.beta * float(d[1, 0] - d[2, 0])) * 2**opt.gamma
    )


def test_realized_risk_history_is_not_rescored():
    c = CARE(2, Options(detector="history", rho=0.2))
    for _ in range(2):
        c.predict(torch.tensor([[0.45], [0.42]]))
        c.observe(0)
    assert c.risks.tolist() == [[1, 1], [0, 0]]
    assert c.thresholds.tolist() == pytest.approx([0.24, 0.24])


def test_prediction_must_precede_feedback():
    c = CARE(3)
    with pytest.raises(RuntimeError):
        c.observe(0)
    c.predict(SCORES)
    with pytest.raises(RuntimeError):
        c.predict(SCORES)
    with pytest.raises(RuntimeError):
        c.state_dict()
    with pytest.raises(ValueError):
        c.observe(-1)
    c.observe(0)
    assert len(c.risks) == 1


def test_resume_exact_random_sequence_and_window(tmp_path):
    c = CARE(3, seed=42)
    c.predict(SCORES)
    c.observe(0)
    path = tmp_path / "state.pt"
    torch.save(c.state_dict(), path)
    loaded = CARE.from_state_dict(torch.load(path, weights_only=True))
    for target in (1, 2, 0, 0):
        last = c.starts.clone()
        assert c.predict(SCORES) == loaded.predict(SCORES)
        c.observe(target)
        loaded.observe(target)
        assert (c.starts >= last).all()
        torch.testing.assert_close(c.starts, loaded.starts)
        torch.testing.assert_close(c.thresholds, loaded.thresholds)
        torch.testing.assert_close(c.weights, loaded.weights)


def test_empty_and_fixed():
    c = CARE(2, Options(detector="fixed"))
    assert c.predict(torch.zeros(2, 3)).indices == []
    c.observe(1)
    assert c.thresholds.tolist() == [0.5, 0.5]
    assert c.sizes.sum() == 0


def test_errors_and_finite_ties():
    with pytest.raises(ValueError):
        CARE(1)
    c = CARE(3)
    for invalid in (SCORES[:1], SCORES * 2, SCORES * float("nan"), torch.empty(3, 0)):
        with pytest.raises(ValueError):
            c.predict(invalid)
    for _ in range(3):
        c.predict(torch.zeros(3, 2))
        c.observe(1)
    assert torch.isfinite(c.losses).all()
    assert torch.isfinite(c.thresholds).all()

import pytest
import torch

from care_recsys.data import (
    Event,
    bootstrap,
    examples,
    movielens,
    read_events,
    vocabulary,
    write_events,
)
from care_recsys.model import ModelConfig, SASRec, probabilities, train_expert

torch.set_num_threads(1)


def test_prefix_nonleakage_padding_and_gradient():
    net = SASRec(5, ModelConfig(width=12, length=6, heads=2, dropout=0)).eval()
    a = torch.tensor([[2, 3, 4, 5], [4, 5, 0, 0]])
    other = a.clone()
    other[0, 3] = 6
    torch.testing.assert_close(net.encode(a)[0, :3], net.encode(other)[0, :3])
    torch.testing.assert_close(net(a)[1], net(a[1:, :2])[0])
    for invalid in ([[0, 0]], [[1, 0, 2]]):
        with pytest.raises(ValueError):
            net(torch.tensor(invalid))
    net.train()
    net(a).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.item.weight.grad[0].count_nonzero() == 0
    assert net.item.weight.grad[2:].abs().sum() > 0


def test_catalog_time_cutoff_and_oov():
    rows = [
        Event("a", "x", 1),
        Event("b", "y", 1),
        Event("a", "y", 2),
        Event("a", "z", 3),
        Event("a", "x", 4),
    ]
    names = vocabulary(rows, 3)
    assert names == ["x", "y"]
    pairs = examples(rows, names, 2)
    assert [(s.history, s.target) for s in pairs] == [([2, 0], 1), ([2, 3], -1), ([3, 1], 0)]
    assert bootstrap(pairs, 5) == pairs


def test_timestamp_contract(tmp_path):
    path = tmp_path / "events"
    for times in ((1, 1), (2, 1)):
        write_events(
            [Event("a", "x", times[0]), Event("b", "y", times[0]), Event("a", "z", times[1])],
            path,
        )
        with pytest.raises(ValueError):
            read_events(path)


def test_movielens_adapter(tmp_path):
    path = tmp_path / "u.data"
    path.write_text("2\t3\t4\t12\n1\t4\t2\t10\n2\t5\t5\t12\n1\t2\t5\t11\n")
    assert movielens(path) == [Event("1", "2", 11), Event("2", "3", 12)]


def test_bootstrap_training_replay():
    rows = [Event(str(u), str((u + t) % 3), t) for t in range(4) for u in range(4)]
    samples = examples(rows, ["0", "1", "2"], 3)
    opts = dict(seed=7, epochs=2, batch_size=4, lr=0.001, negatives=50)
    cfg = ModelConfig(width=8, length=3)
    net, loss = train_expert(samples, 3, cfg, **opts)
    second, other = train_expert(samples, 3, cfg, **opts)
    assert loss == pytest.approx(other)
    scores = probabilities([net, second], torch.tensor([[2, 3, 0]]))
    assert scores.shape == (1, 2, 3)
    torch.testing.assert_close(scores[:, 0], scores[:, 1])
    assert ((0 < scores) & (scores < 1)).all()

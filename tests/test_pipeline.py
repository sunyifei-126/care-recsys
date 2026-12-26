import json
import subprocess
import sys

import pytest
import torch

from care_recsys.data import Event, write_events
from care_recsys.pipeline import fit, load, predict, replay

torch.set_num_threads(1)


@pytest.fixture()
def small(tmp_path):
    events = tmp_path / "events.jsonl"
    cfg = tmp_path / "config.json"
    ckpt = tmp_path / "train.pt"
    rows = [Event(str(u), str((u + t) % 3), t) for t in range(11) for u in range(3)]
    rows.extend([Event("2", "new", 11), Event("cold", "1", 12), Event("cold", "0", 13)])
    write_events(rows, events)
    cfg.write_text(
        json.dumps(
            {
                "seed": 1,
                "experts": 2,
                "display": 1,
                "train_until": 6,
                "test_from": 9,
                "model": {"width": 8, "length": 4, "layers": 1, "dropout": 0.0},
                "train": {"epochs": 1, "batch_size": 4, "lr": 0.001, "negatives": 5},
                "care": {"initial": 0.0, "rho": 0.001},
            }
        )
    )
    fit(events, cfg, ckpt)
    return rows, events, ckpt


def test_frozen_and_online_cutoff(small, tmp_path):
    _, events, ckpt = small
    frozen = tmp_path / "frozen"
    result = replay(events, ckpt, frozen)
    assert (result["calibration"], result["test"]) == (9, 7)
    assert result["unknown_test_skipped"] == 1 and result["no_history_skipped"] == 1
    assert result["size"] == 3 and result["display_size"] == 1
    assert result["display_recall"] < result["recall"]
    assert result["volatility"] == 0
    state = frozen / "state.pt"
    saved, _ = load(state)
    assert len(saved["streams"]["0"]["losses"]) == 3
    assert len(saved["streams"]["cold"]["losses"]) == 0
    before = predict(state, "0", ["1", "2"])
    assert before == predict(state, "0", ["1", "2"])
    assert before["saved_stream"]
    assert not predict(state, "unseen", ["unknown"])["saved_stream"]
    with pytest.raises(ValueError, match="fit checkpoint"):
        replay(events, state, tmp_path / "again")
    online = tmp_path / "online"
    replay(events, ckpt, online, online=True, utility="mrr", uniform=True)
    updated, _ = load(online / "state.pt")
    assert len(updated["streams"]["0"]["losses"]) == 5
    assert updated["config"]["care"]["eta"] == 0


def test_future_feedback_cannot_change_current_prediction(small, tmp_path):
    rows, events, ckpt = small
    replay(events, ckpt, tmp_path / "a", online=True)
    rows[27] = Event("0", "1", 9)
    write_events(rows, events)
    replay(events, ckpt, tmp_path / "b", online=True)

    def trace(name):
        return [
            json.loads(line)
            for line in (tmp_path / name / "trace.jsonl").read_text().splitlines()
        ]

    a, b = trace("a"), trace("b")
    assert a[:9] == b[:9]
    assert a[9]["target"] != b[9]["target"]
    for key in ("thresholds", "weights", "items", "expert_sizes", "cutoff"):
        assert a[9][key] == b[9][key]
    assert a[10:12] == b[10:12]  # Other users have separate controllers.
    rows[0] = Event("0", "1", 0)
    write_events(rows, events)
    with pytest.raises(ValueError, match="prefix"):
        replay(events, ckpt, tmp_path / "c")


def test_cli_from_outside_checkout(small, tmp_path):
    _, events, ckpt = small

    def run(*args):
        text = subprocess.check_output(
            [sys.executable, "-m", "care_recsys.cli", *args], cwd=tmp_path, text=True
        )
        return json.loads(text)

    out = tmp_path / "eval"
    result = run("evaluate", events, ckpt, out, "--online", "--detector", "concept")
    assert result["options"]["detector"] == "concept"
    prediction = run("predict", out / "state.pt", "1", "0", "1")
    assert len(prediction["items"]) == 1
    assert prediction["items"][0]["support"] == 1

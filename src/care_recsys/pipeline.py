"""Chronological fitting, calibration, evaluation and prediction."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .calibration import CARE, Options, utilities
from .data import FIRST, batches, encode, examples, read_events, vocabulary
from .model import ModelConfig, SASRec, probabilities, train_expert


def save(payload, path: Path):
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(payload, path)


def digest(rows, end):
    prefix = hashlib.sha256()
    for row in rows:
        if row.time < end:
            prefix.update(json.dumps(asdict(row), sort_keys=True).encode())
    return prefix.hexdigest()


def fit(data: Path, config: Path, checkpoint: Path):
    if checkpoint.resolve() in (data.resolve(), config.resolve()):
        raise ValueError("choose a separate checkpoint path")
    cfg = json.loads(config.read_text())
    if cfg["train_until"] >= cfg["test_from"] or cfg["display"] < 1:
        raise ValueError("check chronological boundaries and display size")
    CARE(cfg["experts"], Options(**cfg["care"]))
    model_cfg = ModelConfig(**cfg["model"])
    rows = [r for r in read_events(data) if r.time < cfg["train_until"]]
    items = vocabulary(rows, cfg["train_until"])
    samples = examples(rows, items, model_cfg.length)
    states, losses = [], []
    for i in range(cfg["experts"]):
        model, loss = train_expert(
            samples, len(items), model_cfg, seed=cfg["seed"] + i, **cfg["train"]
        )
        states.append(model.state_dict())
        losses.append(loss)
    save(
        {
            "version": 1,
            "config": cfg,
            "items": items,
            "models": states,
            "prefix": digest(rows, cfg["train_until"]),
        },
        checkpoint,
    )
    return {"pairs": len(samples), "catalog": len(items), "epoch_bce": losses}


def load(checkpoint: Path):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle["version"] != 1:
        raise ValueError("unsupported checkpoint")
    cfg = bundle["config"]
    models = []
    for state in bundle["models"]:
        net = SASRec(len(bundle["items"]), ModelConfig(**cfg["model"]))
        net.load_state_dict(state)
        models.append(net.eval())
    if len(models) != cfg["experts"]:
        raise ValueError("ensemble size mismatch")
    return bundle, models


def new_stream(user: str, cfg: dict, opt: Options):
    seed = (cfg["seed"] + int.from_bytes(hashlib.sha256(user.encode()).digest()[:4], "big")) % (
        2**63
    )
    return CARE(cfg["experts"], opt, seed)


def replay(
    data: Path,
    checkpoint: Path,
    output: Path,
    *,
    online: bool = False,
    detector: str | None = None,
    utility: str | None = None,
    uniform: bool = False,
):
    bundle, models = load(checkpoint)
    if "streams" in bundle:
        raise ValueError("start replay from a fit checkpoint")
    cfg = bundle["config"]
    rows = read_events(data)
    if digest(rows, cfg["train_until"]) != bundle["prefix"]:
        raise ValueError("training prefix differs from the checkpoint")
    opt = Options(**cfg["care"])
    opt = replace(
        opt,
        detector=detector or opt.detector,
        utility=utility or opt.utility,
        eta=0.0 if uniform else opt.eta,
    )
    items = bundle["items"]
    pairs = [
        s
        for s in examples(rows, items, models[0].cfg.length)
        if s.event.time >= cfg["train_until"]
    ]
    usable = [s for s in pairs if s.target >= 0]
    n_test = sum(s.event.time >= cfg["test_from"] for s in usable)
    if not n_test or n_test == len(usable):
        raise ValueError("need known targets with history in both calibration and test slices")
    if output.resolve() == checkpoint.resolve():
        raise ValueError("choose an output directory")
    output.mkdir(exist_ok=True, parents=True)
    for name in ("state.pt", "trace.jsonl", "metrics.json"):
        if (output / name).resolve() in (checkpoint.resolve(), data.resolve()):
            raise ValueError("choose an output separate from the inputs")
    streams = {}
    totals = {}
    previous = {}
    changes = []
    with (output / "trace.jsonl").open("w", encoding="utf-8") as trace:
        offset = 0
        for x, _ in batches(pairs, cfg["train"]["batch_size"]):
            scores = probabilities(models, x)
            for sample, score in zip(pairs[offset : offset + len(x)], scores, strict=True):
                user, t = sample.event.user, sample.event.time
                if user not in streams:
                    streams[user] = new_stream(user, cfg, opt)
                controller = streams[user]
                test = t >= cfg["test_from"]
                pred = controller.predict(score)
                if sample.target < 0:
                    # The target can only be identified as unknown after prediction.
                    controller.discard()
                    continue
                full = pred.indices
                shown = full[: cfg["display"]]
                metrics = utilities(full, sample.target)
                displayed = utilities(shown, sample.target)
                stats = {
                    **metrics,
                    **{f"display_{k}": v for k, v in displayed.items()},
                    "risk": 1 - metrics[opt.utility],
                    "size": len(full),
                    "display_size": len(shown),
                    "empty": int(not full),
                }
                if test:
                    for k, v in stats.items():
                        totals[k] = totals.get(k, 0) + v
                    if previous.get(user):
                        changes.append(len(set(full) ^ previous[user]) / len(previous[user]))
                    previous[user] = set(full)
                record = {
                    "user": user,
                    "time": t,
                    "split": "test" if test else "calibration",
                    "thresholds": controller.thresholds.tolist(),
                    "weights": controller.weights.tolist(),
                    "cutoff": pred.cutoff,
                    "expert_sizes": pred.sizes,
                    "items": [items[i] for i in shown],
                    "target": sample.event.item,
                    **stats,
                }
                if online or not test:
                    controller.observe(sample.target)
                else:
                    controller.discard()
                record["next_thresholds"] = controller.thresholds.tolist()
                record["starts_after"] = controller.starts.tolist()
                print(json.dumps(record), file=trace)
            offset += len(x)
    result = {
        "mode": "online" if online else "frozen",
        "options": asdict(opt),
        "calibration": len(usable) - n_test,
        "test": n_test,
        "unknown_targets_skipped": len(pairs) - len(usable),
        "unknown_test_skipped": sum(
            s.target < 0 and s.event.time >= cfg["test_from"] for s in pairs
        ),
        "no_history_skipped": sum(r.time >= cfg["train_until"] for r in rows) - len(pairs),
        "volatility": sum(changes) / len(changes) if changes else None,
        **{k: v / n_test for k, v in totals.items()},
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    bundle["streams"] = {user: c.state_dict() for user, c in streams.items()}
    bundle["config"]["care"] = asdict(opt)
    save(bundle, output / "state.pt")
    return result


def predict(checkpoint: Path, user: str, history: list[str]):
    bundle, models = load(checkpoint)
    cfg, items = bundle["config"], bundle["items"]
    lookup = {item: i + FIRST for i, item in enumerate(items)}
    x = torch.tensor([encode(history, lookup, models[0].cfg.length)])
    state = bundle.get("streams", {}).get(user)
    controller = (
        CARE.from_state_dict(state) if state else new_stream(user, cfg, Options(**cfg["care"]))
    )
    pred = controller.predict(probabilities(models, x)[0])
    shown = [
        {"item": items[i], "score": score, "support": support}
        for i, score, support in zip(pred.indices, pred.scores, pred.support, strict=True)
    ]
    return {
        "user": user,
        "saved_stream": state is not None,
        "size": len(pred.indices),
        "cutoff": pred.cutoff,
        "thresholds": controller.thresholds.tolist(),
        "weights": controller.weights.tolist(),
        "items": shown[: cfg["display"]],
    }

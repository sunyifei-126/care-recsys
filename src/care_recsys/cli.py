"""Command line for chronological recommendation experiments."""

import argparse
import json
from pathlib import Path

import torch

from .calibration import DETECTORS, UTILITIES
from .data import movielens, synthetic, write_events
from .pipeline import fit, predict, replay


def main():
    parser = argparse.ArgumentParser(description="CARE recommendation sets on CPU")
    sub = parser.add_subparsers(dest="command", required=True)
    synth = sub.add_parser("demo", help="Generate a stream with a controlled preference change")
    synth.add_argument("output", type=Path)
    synth.add_argument("--seed", type=int, default=7)
    ml = sub.add_parser("movielens", help="Convert a local MovieLens 100K u.data")
    ml.add_argument("source", type=Path)
    ml.add_argument("output", type=Path)
    train = sub.add_parser("train", help="Fit a bootstrap ensemble")
    train.add_argument("data", type=Path)
    train.add_argument("config", type=Path)
    train.add_argument("checkpoint", type=Path)
    run = sub.add_parser("evaluate", help="Calibrate and evaluate on chronological slices")
    run.add_argument("data", type=Path)
    run.add_argument("checkpoint", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--online", action="store_true", help="Update after each test prediction")
    run.add_argument("--uniform", action="store_true", help="Keep votes equally weighted")
    run.add_argument("--detector", choices=DETECTORS)
    run.add_argument("--utility", choices=UTILITIES)
    query = sub.add_parser("predict", help="Make one read-only prediction from an item history")
    query.add_argument("checkpoint", type=Path)
    query.add_argument("user")
    query.add_argument("history", nargs="+")
    args = vars(parser.parse_args())
    command = args.pop("command")
    torch.set_num_threads(1)
    if command in ("demo", "movielens"):
        output = args.pop("output")
        if command == "movielens" and args["source"].resolve() == output.resolve():
            parser.error("input and output must differ")
        events = synthetic(**args) if command == "demo" else movielens(args["source"])
        write_events(events, output)
        result = {"events": len(events), "first": events[0].time, "last": events[-1].time}
    else:
        result = {"train": fit, "evaluate": replay, "predict": predict}[command](**args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

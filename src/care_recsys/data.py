"""Timestamped positive events and next-item examples for a fixed catalog."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

PAD, UNKNOWN, FIRST = 0, 1, 2


@dataclass(frozen=True)
class Event:
    user: str
    item: str
    time: int

    def __post_init__(self):
        if type(self.time) is not int or any(
            not isinstance(s, str) or not s.strip() for s in (self.item, self.user)
        ):
            raise ValueError("require nonempty string user/item and integer time")


def read_events(path: Path) -> list[Event]:
    rows = []
    previous = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = Event(**json.loads(line))
            if rows and row.time < rows[-1].time:
                raise ValueError("sort by time")
            if previous.get(row.user) == row.time:
                raise ValueError("ambiguous simultaneous feedback for this user")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {n}: {exc}") from exc
        rows.append(row)
        previous[row.user] = row.time
    if not rows:
        raise ValueError("no events")
    return rows


def write_events(rows: list[Event], path: Path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(vars(row), ensure_ascii=False), file=out)


def synthetic(seed: int = 7) -> list[Event]:
    """Four rings of eight items. Direction changes after the first 60 timestamps."""
    rng = random.Random(seed)
    positions = [rng.randrange(8) for _ in range(48)]
    rows = []
    for t in range(108):
        for u, pos in enumerate(positions):
            rows.append(Event(f"u{u}", f"i{(u % 4) * 8 + pos:02d}", t))
            delta = 1 if t < 59 else -1
            positions[u] = (pos + (delta if rng.random() < 0.94 else rng.randrange(8))) % 8
    return rows


def movielens(path: Path) -> list[Event]:
    """Take the first positive in file order for each user and timestamp."""
    rows = {}
    with path.open(encoding="ascii") as source:
        for line in source:
            user, item, rating, time = map(int, line.split())
            if rating >= 4:
                rows.setdefault((time, user), Event(str(user), str(item), time))
    if not rows:
        raise ValueError("no positive ratings")
    return [rows[k] for k in sorted(rows)]


def vocabulary(rows: list[Event], train_until: int) -> list[str]:
    items = sorted({r.item for r in rows if r.time < train_until})
    if len(items) < 2:
        raise ValueError("need at least two training items")
    return items


def encode(history: list[str], lookup: dict[str, int], length: int) -> list[int]:
    if not history:
        raise ValueError("at least one history item required")
    ids = [lookup.get(name, UNKNOWN) for name in history[-length:]]
    return ids + [PAD] * (length - len(ids))


@dataclass(frozen=True)
class Sample:
    event: Event
    history: list[int]
    target: int  # catalog column, -1 for an out-of-catalog observation


def examples(rows: list[Event], items: list[str], length: int) -> list[Sample]:
    lookup = {name: idx + FIRST for idx, name in enumerate(items)}
    histories = defaultdict(list)
    samples = []
    for row in rows:
        seen = histories[row.user]
        if seen:
            samples.append(
                Sample(row, encode(seen, lookup, length), lookup.get(row.item, UNKNOWN) - FIRST)
            )
        seen.append(row.item)
    return samples


def bootstrap(samples: list[Sample], seed: int) -> list[Sample]:
    """Resample whole users with replacement, preserving their prefix/target pairs."""
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.event.user].append(sample)
    if not groups:
        raise ValueError("no training pairs")
    users = random.Random(seed).choices(sorted(groups), k=len(groups))
    return [s for user in users for s in groups[user]]


def batches(samples: list[Sample], batch_size: int):
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        x = torch.tensor([s.history for s in batch], dtype=torch.long)
        y = torch.tensor([s.target for s in batch], dtype=torch.long)
        yield x, y

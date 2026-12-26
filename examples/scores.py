"""Run an existing ensemble through CARE without fitting a backbone."""

import json
from pathlib import Path

import torch

from care_recsys import CARE

stream = CARE(3, seed=7)
for line in Path(__file__).with_name("scores.jsonl").read_text().splitlines():
    row = json.loads(line)
    result = stream.predict(torch.tensor(row["scores"]))
    print([row["items"][i] for i in result.indices])
    stream.observe(row["items"].index(row["clicked"]))
    print("next thresholds", stream.thresholds.tolist())

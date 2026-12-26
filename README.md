# CARE · Adaptive calibration for sequential recommendation

[中文](README.zh-CN.md) · [Method & equations](docs/method.md) · [Data and experiments](docs/experiments.md)

How many items should a recommender return when a user's preferences change? This PyTorch project implements [CARE: Adaptive Calibration for Reliable Recommendations](https://proceedings.mlr.press/v306/bisht26b.html) (ICML 2026). Frozen rankers vote on a variable-size recommendation set. After a click, each ranker adjusts its own threshold using feedback from a detected time window.

## What's included

- A **score-only API** that accepts probabilities from an existing ensemble. Try [two rounds of feedback](examples/scores.py) without training.
- An end-to-end **SASRec** pipeline with user-level bootstrap sampling, chronological splits, checkpoints and a MovieLens 100K converter.
- **Online and frozen evaluation**, component ablations, separate full-set and display metrics, plus a chart of the response to drift.

## Run on CPU

Use Python 3.11+ in a fresh environment. Run from this directory.

```bash
python -m pip install -e '.[dev]'
care demo runs/events.jsonl
care train runs/events.jsonl configs/demo.json runs/experts.pt
care evaluate runs/events.jsonl runs/experts.pt runs/online --online
care predict runs/online/state.pt u0 i03 i02 i01
care evaluate runs/events.jsonl runs/experts.pt runs/frozen
python examples/compare.py runs/online/trace.jsonl runs/frozen/trace.jsonl runs/drift.svg
```

Open `runs/drift.svg` in a browser. Each point averages users at one timestamp. The background changes where the synthetic transition rule reverses. Inspect `metrics.json` for the test summary and `trace.jsonl` for individual decisions. Each run saves its own `state.pt` with rankers, item vocabulary, per-user calibration history and random generator states.

The query uses history in oldest-to-newest order. One run returned `size=9` with `i02` ranked first (score 0.8794, support 1.0). The score is the weighted mean of model probabilities. Support is the total vote weight. `items` contains at most 15 entries by default. A valid response can be empty.

## Connect your own rankers

```python
from care_recsys import CARE
import torch

stream = CARE(3, seed=7)
scores = torch.tensor([[.91, .30, .20], [.80, .20, .40], [.84, .10, .30]])
recommendation = stream.predict(scores)
print(recommendation.indices)       # [0]
stream.observe(1)
print(stream.thresholds.tolist())   # [0.455, 0.455, 0.455]
```

The three rows are experts. Columns must refer to the same candidate items across rows. Item 1 missed all three sets, so the next thresholds fell by 0.045. Use one controller per stream. Finish a round with `observe(column)` or `discard()` before predicting again. See [the input example](examples/scores.jsonl).

## A controlled preference change

The demo has 48 users and 32 items. At time 60 the direction of movement around each user's item ring flips. Both methods start the test from the same calibration prefix and use the same rankers and random draws.

| Test policy | Full-set Recall | Mean items | Recall in the final 12 steps |
| --- | ---: | ---: | ---: |
| Freeze after calibration | 5.25% | 1.23 | 6.60% |
| Update after feedback | 61.46% | 5.95 | 81.42% |

Measured on 2,304 synthetic test events with `configs/demo.json`, seed 7, Python 3.12 and PyTorch 2.15 on CPU. Online updating increased exposure by about 4.72 items per event. Recall remained below the 90% target. This comparison measures adaptation at different set sizes. It cannot establish an improvement at equal exposure or reproduce a paper benchmark.

## Experiments and code map

```bash
care evaluate runs/events.jsonl runs/experts.pt runs/ldd --online --detector ldd
care evaluate runs/events.jsonl runs/experts.pt runs/ndcg --online --utility ndcg
care evaluate runs/events.jsonl runs/experts.pt runs/uniform --online --uniform
python -m pytest -q
```

1. [Events and prefixes](src/care_recsys/data.py) build a training-only vocabulary and histories.
2. [Causal rankers](src/care_recsys/model.py) map histories to per-item scores.
3. [CARE](src/care_recsys/calibration.py) implements voting, segment selection and feedback updates.
4. [Replay](src/care_recsys/pipeline.py) separates calibration, testing and read-only prediction.
5. [Experiment guide](docs/experiments.md) covers MovieLens, configuration and the output schema.

The project covers the online controller and one backbone family. The demo uses a single chronological split, full-catalog scoring and a small training budget. [Implementation notes](docs/method.md) detail the differences from the five-dataset study.

## Reference

Nitin Bisht, Huan Huo, Xiuwen Gong, Guandong Xu. [CARE: Adaptive Calibration for Reliable Recommendations](https://proceedings.mlr.press/v306/bisht26b.html). ICML 2026, PMLR 306, pp. 8340–8372. [Preprint](https://arxiv.org/abs/2612.38501) · [Full text](https://arxiv.org/html/2612.38501v1)

[MIT license](LICENSE) for the code. External datasets have their own terms.

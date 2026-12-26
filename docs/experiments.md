# Data and experiments

## Event contract

Each UTF-8 JSONL line is one positive interaction. IDs are nonempty strings, time is an integer. Choose one time unit for data and split boundaries.

```jsonl
{"user":"u0","item":"i02","time":0}
{"user":"u1","item":"i21","time":0}
{"user":"u0","item":"i03","time":1}
```

Sort by nondecreasing time. Two events for the same user at one timestamp are ambiguous and rejected. Different users may share a timestamp. Each user's first event initializes history. An event only enters the next prefix **after** its own prediction. Store recent items oldest first, truncate from the left and pad on the right. PAD = 0, unknown = 1, catalog embeddings begin at 2. Classifier columns begin at zero and exclude both reserved IDs.

The training vocabulary is a sorted list of unique training items. Unknown targets stay in later histories as unknowns. On an unknown target, the round is closed after scoring without a calibration update and excluded from metrics. `unknown_targets_skipped`, `unknown_test_skipped` and `no_history_skipped` expose exclusions. Report these alongside conditional performance.

## Split and run

| Interval | Model | Calibration state |
| --- | --- | --- |
| time < train_until | Bootstrap users and fit experts | No updates |
| train_until ≤ time < test_from | Frozen | Predict, then update |
| time ≥ test_from | Frozen | Freeze calibration by default, or update after scoring with `--online` |

Use [demo.json](../configs/demo.json) for 48 users, four eight-item rings and 108 timesteps. The first 48 steps train the model. The next 12 calibrate it. Steps 60–107 reverse the transition direction with occasional random moves. Each expert uses a different user bootstrap and optimizer seed. The simulation seed and model seed can be varied independently via `care demo --seed` and the JSON config.

The training checkpoint stores the model configuration and a digest of the train prefix. Evaluation checks the prefix and always starts from `experts.pt`. Use distinct output directories to keep runs. The CLI prediction command reads a checkpoint without modifying it, so repeated identical predictions reuse the saved random state. Supply the full recent history yourself. New users start at the configured thresholds. Only load checkpoints you trust.

For a continuing stream with feedback, keep the Python controller alive. Save `stream.state_dict()` between rounds and restore with `CARE.from_state_dict(state)`. Each prediction needs one feedback event or an explicit discard. Delayed, out-of-order updates are outside this interface.

## MovieLens 100K

Obtain [MovieLens 100K from GroupLens](https://grouplens.org/datasets/movielens/100k/) and review the [original README and terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) before use. Keep the data local. Follow the citation, redistribution and commercial-use conditions. For the dataset, cite F. Maxwell Harper and Joseph A. Konstan, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), 2015.

Extract the archive under `data/`. The adapter reads tab-separated user, movie, rating and Unix seconds from `u.data`. Ratings at least 4 are positives. For simultaneous positives we retain the first in file order and drop the others to avoid inventing a temporal order. This target is the next positive rating.

```bash
care movielens data/ml-100k/u.data runs/ml.jsonl
care train runs/ml.jsonl configs/movielens.json runs/ml.pt
care evaluate runs/ml.jsonl runs/ml.pt runs/ml-online --online
```

The [MovieLens configuration](../configs/movielens.json) sets boundaries at 1998-02-18 and 1998-03-21 UTC, with two attention layers, one head, width 50, length 50 and 50 sampled training negatives. Ten epochs are a starting budget. Predicted sets include the entire training catalog as candidates, even for repeated items. The converter has a small format test. The reported demo numbers use synthetic events only.

## Paired comparisons

Use identical input and the same fitted checkpoint. Each run reuses the seeded user-level draws.

| Flag | Change |
| --- | --- |
| `--detector both` | Use both change terms |
| `--detector ldd` | Keep the relative loss-gap term |
| `--detector concept` | Keep the best-expert comparison term |
| `--detector history` | Estimate risk over all feedback since the start |
| `--detector fixed` | Freeze initial thresholds and uniform weights throughout |
| `--uniform` | Disable only the cumulative-size penalty |
| `--utility recall`, `mrr` or `ndcg` | Select the gain used in each expert's feedback loop |

In `metrics.json`, unprefixed metrics use the full set, `display_*` metrics use the configurable cap, `risk` is one minus the chosen aggregate gain, and `empty` is the fraction of empty sets. `size` and `display_size` are means. Volatility follows Appendix F.4, the size of the symmetric difference divided by the previous full set size, averaged over consecutive test decisions for the same user. We skip pairs with an empty previous set and return null if none remain.

In `trace.jsonl`, `thresholds`, `weights`, `cutoff` and `expert_sizes` describe the decision. `items` lists displayed IDs, `target` records feedback, `next_thresholds` and `starts_after` describe the subsequent state. To reproduce the last column of the [results table](../README.md), average `recall` over rows at times 96–107 separately for each demo run.

## Check the package

```bash
ruff check src examples tests
python -m pytest -q
python -m build
```

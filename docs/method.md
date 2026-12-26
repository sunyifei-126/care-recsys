# From model scores to an adaptive set

Follow [Sections 3–4 and Algorithm 1 in the preprint](https://arxiv.org/html/2612.38501v1). The paper calls the online optimization loop DAUO. Equation numbers below refer to that version.

## One round

| Paper | Implementation | Invariant |
| --- | --- | --- |
| (2), (6)–(8) | `CARE.predict` | Per-expert score **≥** threshold, weighted support **>** random cutoff |
| (3)–(5), Appendix D | `CARE.observe` and `utilities` | A miss costs one. Ranking gains use one-based ranks among admitted items |
| (9) | `CARE.weights` | The next vote uses cumulative **uncapped** expert set sizes |
| (10)–(12) | `divergences` | Compare current predictive losses with candidate starts |
| (13) | `posterior` | Softmax over time separately per model. A start can only move forward |
| (14)–(15) | `CARE.observe` | Average realized historical risks over the selected inclusive window |

Let `P` have shape `[L, N]` for L experts and N candidate items. No padding columns are allowed in P. Every row uses the same item order. The implementation lets all experts score every user, including users omitted from a particular bootstrap draw. SASRec uses shared item IDs without a user embedding.

For each expert form the indicator `A[l,i] = P[l,i] >= threshold[l]`. The support vector is `weights @ A`. Draw one uniform number u per user round. Keep columns with support above `(1 + u) / 2`. Sort by `weights @ P`, preserving input order on ties. Exposure caps apply only after voting.

Once column y is observed, the controller keeps **two histories**.

- Change detection uses bounded positive loss `-log(max(P[l,y], eps))`. This score responds even if the recommended set stays the same.
- Calibration uses `1 - gain` for the expert's actual set on that round. The gain for a hit at rank r is 1, `1/r` or `1/log2(1+r)` for Recall, MRR or NDCG. Misses have zero gain. Old sets are never reconstructed with new thresholds.

## Window selection and updates

For a candidate start c and latest time t, write `gap(s,l,j) = loss[s,l] - loss[s,j]`. The discrepancy term takes the maximum over peers j distinct from l. We use the chronological orientation of Eq. 10, current loss gap in the numerator. The denominator receives the signed epsilon offset before taking its absolute value. A machine-epsilon floor handles exact cancellation. The second term compares losses against the best expert at each timestamp.

```text
ldd[l] = max_j abs(log(abs(gap(t,l,j) / (gap(c,l,j) + eps)) + eps))
con[l] = log((loss[t,l] + loss[c,l] + eps) / (min(loss[t]) + min(loss[c]) + eps))
log_weight[c,l] = -beta * (ldd[l] + con[l]) + gamma * log(t-c+1)
```

For Eq. 13 we normalize the product of the exponential term and length prior across candidate starts. We evaluate the same expression at c = t. The earliest maximizing start wins ties. In `trace.jsonl`, starts are zero-based indices into each user's observed calibration rounds, including observed test feedback in online mode. They are separate from input timestamps.

```text
threshold[l] -= rho * (window_mean_risk[l] - alpha)
cumulative_size[l] += sum(A[l])
next_weights = softmax(-eta * cumulative_size)
```

A high window risk lowers the threshold. Eq. 15 is unprojected, so a threshold can leave [0, 1]. This can admit all or none of the candidates. Target risk is a control parameter. No finite trace is guaranteed to reach it. In particular a larger set cannot repair a poor within-set rank for every utility.

## Implementation boundaries

- Appendix D supplies beta 0.7, gamma 1.1 and threshold step 0.05. We use `rho` for this step and `eta` for the size penalty as in Eqs. 15 and 9. The initial threshold, eta, numerical epsilon and random seeds are explicit engineering choices. Epsilon here serves numerical stability. We do not estimate a confidence bound.
- [Model](../src/care_recsys/model.py) uses pre-normalized causal attention, learned positions, a two-layer feed-forward block per layer and an untied catalog projection. Only the last valid state scores a prefix. Binary logistic loss sums the positive loss and mean sampled negative loss. Negative columns are distinct, exclude the target and may include previously seen items. No future positives are removed.
- Appendix E describes five chronological batches, 50-core filtering, sampled evaluation and repeated trials. Here a single global time split and full training catalog make the prediction set inspectable. Synthetic drift and the MovieLens recipe use their own budgets. The frozen variant still sees newly observed histories while thresholds and vote weights stay fixed.
- The controller uses float64 CPU arithmetic, independent per-user random streams and checkpointable histories. With T observations, a step uses O(T L²) discrepancy work and O(L N + T L²) temporary storage plus sorting. Retained histories use O(T L) per user. Exact replay favors short streams. There is no hidden sliding-window truncation.

## Small check

For two experts that select 1 and 2 items, an initial equal vote and `eta = log(2)` produce next weights `[2/3, 1/3]`. If only the second expert hit the target, `rho = 0.1`, `alpha = 0.1` and initial thresholds of 0.5 give `[0.41, 0.51]`. [Numerical tests](../tests/test_calibration.py) check this example, posterior normalization, masking and restart equivalence.

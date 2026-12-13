# Stage 1 results

- Train: 3,046,186 rows, 2,296 laundering (0.075%), 2022-09-01 00:00 to 2022-09-06 13:33
- Validation: 1,015,300 rows, 1,083 laundering (0.107%), 2022-09-06 13:34 to 2022-09-08 16:08
- Test: 1,015,751 rows, 1,143 laundering (0.113%), 2022-09-08 16:09 to 2022-09-10 23:59
- Models are fitted on train only.
- LightGBM settings, its warm-up and thresholds are chosen on validation only.
- The warm-up applies to LightGBM only; the rule and LR use all of train.
- The ACH rule keeps its fixed threshold (it flags ACH or not).
- Test was re-scored once more on 2026-12-13, after the LightGBM warm-up comparison was added; every choice was still made on validation only.
- Top N alerts per day: N = 100; equal scores are ordered at random.
- PR-AUC is average precision; random scores about the laundering share.

## Results

| Model | Part | Threshold | Precision | Recall | F1 | PR-AUC | Caught in top 100/day |
|---|---|---|---|---|---|---|---|
| Rule: flag all ACH | validation | 0.5000 | 0.0075 | 0.8541 | 0.0149 | 0.0066 | 4 / 1083 |
| Rule: flag all ACH | test | 0.5000 | 0.0072 | 0.8740 | 0.0143 | 0.0065 | 1 / 1143 |
| Logistic Regression | validation | 0.9781 | 0.0333 | 0.2244 | 0.0580 | 0.0219 | 10 / 1083 |
| Logistic Regression | test | 0.9781 | 0.0185 | 0.3281 | 0.0350 | 0.0196 | 18 / 1143 |
| LightGBM | validation | 0.9825 | 0.3769 | 0.2050 | 0.2656 | 0.1841 | 141 / 1083 |
| LightGBM | test | 0.9825 | 0.2598 | 0.2196 | 0.2380 | 0.1401 | 114 / 1143 |

## LightGBM warm-up choice (validation PR-AUC)

| warmup_days_dropped | train_rows | best_val_pr_auc | chosen |
|---|---|---|---|
| 0 | 3046186 | 0.1611 |  |
| 1 | 1931265 | 0.1841 | yes |

## LightGBM tuning with 1 warm-up day(s) dropped (validation PR-AUC)

| learning_rate | min_child_samples | num_leaves | trees | val_pr_auc |
|---|---|---|---|---|
| 0.1 | 50 | 31 | 659 | 0.1841 |
| 0.1 | 50 | 127 | 106 | 0.1711 |
| 0.1 | 500 | 127 | 98 | 0.1682 |
| 0.05 | 50 | 127 | 130 | 0.1672 |
| 0.05 | 500 | 127 | 232 | 0.1652 |
| 0.05 | 50 | 31 | 302 | 0.1644 |
| 0.05 | 500 | 31 | 561 | 0.1637 |
| 0.1 | 500 | 31 | 147 | 0.1624 |

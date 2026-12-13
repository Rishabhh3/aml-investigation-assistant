# Stage 1 results

- Train: 3,046,186 rows, 2,296 laundering (0.075%), 2022-09-01 00:00 to 2022-09-06 13:33
- Validation: 1,015,300 rows, 1,083 laundering (0.107%), 2022-09-06 13:34 to 2022-09-08 16:08
- Test: 1,015,751 rows, 1,143 laundering (0.113%), 2022-09-08 16:09 to 2022-09-10 23:59
- Models are fitted on train only.
- LightGBM settings and thresholds are chosen on validation only.
- The ACH rule keeps its fixed threshold (it flags ACH or not).
- Test was scored once, after all choices were fixed.
- Top N alerts per day: N = 100; equal scores are ordered at random.
- PR-AUC is average precision; random scores about the laundering share.

## Results

| Model | Part | Threshold | Precision | Recall | F1 | PR-AUC | Caught in top 100/day |
|---|---|---|---|---|---|---|---|
| Rule: flag all ACH | validation | 0.5000 | 0.0075 | 0.8541 | 0.0149 | 0.0066 | 4 / 1083 |
| Rule: flag all ACH | test | 0.5000 | 0.0072 | 0.8740 | 0.0143 | 0.0065 | 1 / 1143 |
| Logistic Regression | validation | 0.9781 | 0.0333 | 0.2244 | 0.0580 | 0.0219 | 10 / 1083 |
| Logistic Regression | test | 0.9781 | 0.0185 | 0.3281 | 0.0350 | 0.0196 | 18 / 1143 |
| LightGBM | validation | 0.9835 | 0.2763 | 0.2428 | 0.2585 | 0.1611 | 127 / 1083 |
| LightGBM | test | 0.9835 | 0.2012 | 0.2721 | 0.2313 | 0.1356 | 116 / 1143 |

## LightGBM tuning (validation PR-AUC)

| learning_rate | min_child_samples | num_leaves | trees | val_pr_auc |
|---|---|---|---|---|
| 0.05 | 50 | 127 | 129 | 0.1611 |
| 0.1 | 50 | 127 | 185 | 0.1605 |
| 0.1 | 500 | 31 | 648 | 0.1577 |
| 0.05 | 500 | 127 | 204 | 0.1551 |
| 0.1 | 500 | 127 | 167 | 0.1505 |
| 0.05 | 500 | 31 | 440 | 0.1451 |
| 0.1 | 50 | 31 | 310 | 0.144 |
| 0.05 | 50 | 31 | 82 | 0.1098 |

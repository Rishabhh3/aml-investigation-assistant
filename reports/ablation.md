# Ablation: history features

- LightGBM, tuned on the same grid for each feature set, validation only.
- Train with 1 warm-up day(s) dropped, as in the final model.
- Validation PR-AUC: 0.1841 with history, 0.0740 without.

| features | count | best_val_pr_auc | num_leaves | learning_rate | min_child_samples | trees |
|---|---|---|---|---|---|---|
| All 13 features | 13 | 0.1841 | 31 | 0.1 | 50 | 659 |
| Row features only (no history) | 8 | 0.074 | 127 | 0.1 | 500 | 66 |

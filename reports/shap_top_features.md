# SHAP top features (LightGBM)

- Random validation sample: 20,000 rows.
- Laundering rows: all 1,083 in validation.
- `mean_abs_shap_sample`: how much it moves typical scores (log-odds).
- `mean_shap_laundering`: average push on real cases; + means laundering.

| rank | feature | mean_abs_shap_sample | mean_shap_laundering |
|---|---|---|---|
| 1 | sender_fan_out | 0.6498 | 0.4256 |
| 2 | payment_format | 0.4853 | 3.3999 |
| 3 | sender_hours_since_last | 0.3095 | 2.0131 |
| 4 | sender_payment_count | 0.2158 | 0.0943 |
| 5 | log_amount | 0.2145 | 0.9491 |
| 6 | payment_currency | 0.1368 | 0.3686 |
| 7 | receiver_payment_count | 0.0734 | 0.0615 |
| 8 | hour | 0.0591 | 0.1165 |
| 9 | is_self_transfer | 0.0492 | 0.2372 |
| 10 | is_weekend | 0.0432 | -0.0271 |

# SHAP top features (LightGBM)

- Random validation sample: 20,000 rows.
- Laundering rows: all 1,083 in validation.
- `mean_abs_shap_sample`: how much it moves typical scores (log-odds).
- `mean_shap_laundering`: average push on real cases; + means laundering.

| rank | feature | mean_abs_shap_sample | mean_shap_laundering |
|---|---|---|---|
| 1 | payment_format | 1.0627 | 4.4159 |
| 2 | log_amount | 0.9987 | 1.8611 |
| 3 | sender_payment_count | 0.8088 | 0.8642 |
| 4 | payment_currency | 0.6992 | 0.5108 |
| 5 | sender_fan_out | 0.6512 | 0.1208 |
| 6 | hour | 0.5822 | 0.2878 |
| 7 | receiver_payment_count | 0.5728 | 0.1757 |
| 8 | sender_hours_since_last | 0.4957 | 1.5954 |
| 9 | receiver_fan_in | 0.1707 | 0.1548 |
| 10 | is_self_transfer | 0.1666 | 0.2375 |

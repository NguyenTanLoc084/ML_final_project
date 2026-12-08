# Data dictionary: `bnpl_dataset.csv`

**All rows in the primary BNPL dataset (`bnpl_dataset.csv`) are simulated by `gen_data.py` (seed 42). No external dataset is used for primary BNPL training or model selection (the public UCI dataset is used separately only for external validation).**

Rows: 30,000. Default rate: 10.04%. Missing cells (feature columns): 3.49%. Outlier rows: 0.8%.

The latent variable `financial_discipline ~ N(0,1)` drives behaviour and default risk but is intentionally NOT included in the file.

| Column | Group | Type | Missing % | Min | Max | Description |
|---|---|---|---|---|---|---|
| `customer_id` | - | categorical | 0.0% | - | - | Synthetic customer identifier (not a feature). |
| `age` | demographic | int | 0.0% | 18 | 65 | Age in years (18-65), right-skewed towards young adults. |
| `occupation` | demographic | categorical | 0.0% | - | - | Occupation category (student, office_worker, manual_worker, freelancer, business_owner, unemployed). |
| `city_tier` | demographic | int | 0.0% | 1 | 3 | City tier where the user lives (1 = large city, 3 = small town). |
| `num_dependents` | demographic | float | 9.8% | 0 | 6 | Number of financial dependents. MAR missing (depends on age). |
| `monthly_income` | demographic | float | 11.9% | 0.91 | 1.13e+03 | Declared monthly income, million VND, log-normal by occupation, age and city. MNAR missing (low earners hide income). |
| `account_age_months` | bnpl_behaviour | int | 0.0% | 1 | 72 | Months since the BNPL account was opened. |
| `num_orders_6m` | bnpl_behaviour | int | 0.0% | 0 | 61 | Number of BNPL orders in the last 6 months. |
| `credit_limit` | bnpl_behaviour | float | 0.0% | 1 | 120 | Current BNPL credit limit, million VND. |
| `total_outstanding` | bnpl_behaviour | float | 0.0% | 0.06 | 419 | Total outstanding BNPL balance, million VND. |
| `debt_to_income` | bnpl_behaviour | float | 9.8% | 0.0207 | 1.51 | Monthly debt obligations divided by monthly income. MAR missing (depends on occupation). |
| `credit_utilization` | bnpl_behaviour | float | 8.8% | 0.0041 | 1.07 | Outstanding balance divided by credit limit (0-1.1). MAR missing (depends on account age). |
| `num_late_payments_6m` | bnpl_behaviour | int | 0.0% | 0 | 10 | Number of late instalments in the last 6 months. |
| `avg_days_late` | bnpl_behaviour | float | 0.0% | 0 | 90 | Average days past due for late instalments (0 if never late). |
| `long_tenor_ratio` | bnpl_behaviour | float | 13.3% | 0 | 1 | Share of orders using a long instalment plan (6-12 months). MAR missing (depends on number of orders). |
| `phone_changes_12m` | device_account | int | 0.0% | 0 | 5 | Number of phone number / SIM changes in the last 12 months. |
| `night_activity_ratio` | device_account | float | 12.9% | 0 | 0.792 | Share of app sessions between 00:00 and 05:00. MAR missing (depends on account age). |
| `autodebit_failures_6m` | device_account | int | 0.0% | 0 | 6 | Number of failed automatic debit attempts in the last 6 months. |
| `noise_uniform` | noise | float | 0.0% | 0 | 1 | Pure noise, Uniform(0,1), independent of everything. |
| `noise_normal` | noise | float | 0.0% | -4.59 | 4.61 | Pure noise, Normal(0,1), independent of everything. |
| `default_90d` | - | int | 0.0% | 0 | 1 | Label: 1 if the user reached 90+ days past due within the observation window (simulated Bernoulli). |

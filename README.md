# Financial Stress Prediction from Mobile Money Transactions

**Task:** predict which mobile money customers are likely to experience financial (liquidity) stress in the next 30 days, using six months of transaction history. The target is `liquidity_stress_next_30d` (1 = stressed, 0 = not stressed).

**Why it matters:** mobile money is central to everyday finances across Africa. Before a customer formally defaults, early warning signs often appear in how they use their account. Spotting them early lets financial institutions offer support in time.

## Evaluation

Predictions are probabilities between 0 and 1, scored on two metrics, combined as a weighted average:

| Metric | Weight | What it measures |
|---|---|---|
| Log loss | 60% | How well the predicted probabilities match reality. It punishes confident wrong predictions. |
| ROC-AUC | 40% | How well the model ranks stressed customers above non-stressed ones. |

## Data

The data files are not stored on GitHub. Download `Train (1).csv` and `Test.csv` from the shared Drive folder "financial stress" and place them in the `data/` folder (see "Getting the data").

| File | Rows | Columns | Notes |
|---|---|---|---|
| Train | 40,000 | 184 | Includes the target `liquidity_stress_next_30d` and an `ID` |
| Test | 30,000 | 183 | Same columns without the target |

**Column groups**

- **Customer profile:** `arpu` (average revenue per user), `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`.
- **Activity:** `x_90_d_activity_rate`, the share of days with mobile money activity in the last 90 days.
- **Monthly behaviour, months M1 to M6** (M1 is the most recent month, M6 the oldest). Seven transaction types, each with four measures: the number of transactions (volume), total value, highest single amount, and the number of unique counterparties.
  - `paybill`: bill payments to companies
  - `merchantpay`: payments to merchants
  - `transfer_from_bank`: transfers received from bank accounts
  - `mm_send`: person-to-person transfers sent
  - `received`: person-to-person transfers received
  - `deposit`: cash deposits at agents
  - `withdraw`: cash withdrawals at agents
- **Balance:** `m1_daily_avg_bal` to `m6_daily_avg_bal`, the average daily balance in each month.

Column definitions are in `data_dictionary.csv`.

**Data checks**

- No missing values and no duplicate IDs in either file. A zero in a monthly column means no activity that month.
- 15% of training rows are stressed (6,000 of 40,000), so the classes are imbalanced. Predicting 15% for everyone gives a log loss of **0.4227**, which is the score a model must beat.
- Test categories (gender, region, segment, earning pattern, smartphone) are all present in the training data.

**Repeated customers.** The profile columns identify about 10,000 customers. Each appears 4 times in the training file and 3 times in the test file, as different snapshots, so test customers also appear in the training data. There is no official customer ID, so this was worked out by matching the profile columns. It affects validation, so cross-validation folds are grouped by customer to give an honest estimate of performance on new customers.

## Repo layout

- `financial-stress/notebooks/` - the analysis notebook
- `financial-stress/data/` - put the CSV files here (not stored on GitHub)
- `financial-stress/submissions/` - predictions file *(confirm name once final)*
- `requirements.txt` - Python packages needed

## Getting the data

1. Download `Train (1).csv` and `Test.csv` from the shared Drive folder "financial stress".
2. Place both files in `financial-stress/data/`.

The files are listed in `.gitignore`, so they are never uploaded to GitHub.

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Start Jupyter from the repo folder: `python -m notebook`
3. Open the notebook in `financial-stress/notebooks/` and choose Kernel > Restart & Run All.

The notebook writes the predictions file to `financial-stress/submissions/`.

## Early findings

Stressed customers show a clear change in behaviour in the most recent month:

| | Median total transaction value, M1 | Median monthly average, M2 to M6 |
|---|---|---|
| Not stressed | 108,464 | 151,123 |
| Stressed | 68,603 | 127,823 |

Total value adds up all seven transaction types. The most recent month is about 54% of the earlier level for stressed customers, against about 72% for non-stressed customers.

| | Median balance, M6 (oldest) | Median balance, M1 (most recent) |
|---|---|---|
| Not stressed | 5,113 | 5,413 |
| Stressed | 4,553 | 3,366 |

Balances of stressed customers fall over the six months, while balances of non-stressed customers stay level or rise. Customer segment also matters: 19% of HVC customers and 17% of LVC customers are stressed, against 12.6% of MVC customers. Gender, region, smartphone ownership and earning pattern make little difference on their own.

These findings point to **trend features** (recent behaviour compared with earlier months) as the main source of predictive power.

## Approach

*(To be completed after the final run.)*

- **Features:** trend and recency ratios (M1 against the average of M2 to M6, and slopes), money in against money out, balance change and volatility, number of unique counterparties compared with earlier months, and months with no activity.
- **Preprocessing:** log transform of money columns, scaling, one-hot encoding of categories.
- **Model:** regularised logistic regression.
- **Validation:** 5-fold cross-validation with folds grouped by customer; regularisation strength chosen by log loss.
- **Predictions:** probabilities clipped away from 0 and 1.

## Results

*(To be filled in after the final run. Scores are from cross-validation on the training data.)*

| Model | Log loss | AUC |
|---|---|---|
| Predict 15% for everyone | 0.4227 | - |
| Logistic regression, raw columns only | *to fill* | *to fill* |
| Logistic regression, final features | *to fill* | *to fill* |

## Limitations

*(To be completed after the final run.)*

- Scores come from cross-validation on the training data, not from the hidden test labels.
- Test customers also appear in the training data, so a model that uses customer history would not carry over to entirely new customers.
- Only logistic regression was used; boosted tree models may capture more complex patterns.

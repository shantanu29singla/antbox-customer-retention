# Customer retention targeting

Which customers should get a retention offer, and what is that worth? Built on UCI Online Retail II.

**Live app:** https://shantanu-antbox-retention.streamlit.app

## Results at a glance

Budget 5,000 a quarter (333 offers), offer cost 15, gross margin 30%, save rate 25%.

| Test window starts | A: recency | B: churn only | C: expected value |
|---|---|---|---|
| 10 Dec 2010 | -4,995 | -4,963 | 20,829 |
| 11 Mar 2011 | -4,995 | -4,995 | 4,113 |
| 10 Jun 2011 | -4,995 | -4,995 | 7,757 |
| 10 Sep 2011 (latest) | -4,995 | -4,995 | 4,083 |

**Recommendation.** Use expected value targeting: offer the incentive to the 333 customers with the
highest positive expected value. In the latest test window this earns about 4,100 net on 4,995 spent,
and the four windows range from about 4,100 to 20,800. The biggest risk is that the 25% save rate is
assumed, not measured: below about 14% the latest window loses money, so test it against a group that
gets no offer.

Money is in the data's currency (pounds). The brief gives the offer cost in dollars; the two are
treated as the same unit, with no exchange rate.

## Setup

Needs Python 3.12 or newer.

1. Download the dataset: https://archive.ics.uci.edu/dataset/502/online+retail+ii
2. Put `online_retail_II.xlsx` in `data/raw/`.
3. Create an environment and install the libraries:

       python -m venv .venv
       .venv\Scripts\Activate.ps1        # Windows PowerShell
       source .venv/bin/activate         # macOS or Linux
       python -m pip install -r requirements.txt

## Run everything, in order

    python -m pytest
    python -m src.run_part_a
    python -m src.run_part_b
    python -m src.run_part_c
    python -m src.run_part_d
    python -m src.run_calibration
    python -m src.run_uncertainty
    python -m src.run_slices
    python -m src.run_readme_figures
    streamlit run app/streamlit_app.py

The app only reads `artifacts/test_predictions.csv`, so it runs without the raw data.

## Part A: cleaning and customer table

Start with `reports/data_quality_report.md`. The customer table is `artifacts/customer_table.csv`.

- **Sheet overlap:** both sheets hold early December 2010. One identical copy is removed.
- **Missing Customer ID:** excluded, because churn is measured per customer and no invoice mixes
  lines with and without an ID (`reports/missing_id_profile.csv`).
- **Non-products:** only the listed codes in `src/cleaning.py` are removed (`reports/non_product_codes.csv`).
- **Cancellations:** matched to the latest earlier purchase with the same customer, product and price.
  These links are inferred. Unmatched cancellations are reported and not deducted.
- **Wholesale:** top 1% by net revenue, flagged and kept.
- **Several countries:** the country with most orders (ties alphabetical), plus a flag.
- **Seasonality:** Q4 2010 brought 33.3% of that year's revenue, against 25.2% if sales were even.
  2011 data ends on 9 December, so both years are also compared to that date: 31.2% in 2010 and
  31.4% in 2011, against 20.4% if even (`reports/seasonality.csv`).

## Part B: backtest without leakage

- **Cutoffs:** 10 Sep 2010, 10 Dec 2010, 11 Mar 2011, 10 Jun 2011, 10 Sep 2011. Each predicts the
  next 90 days and the windows do not overlap. Each test trains only on earlier windows. The first
  cutoff is used for training only.
- **Active:** kept a purchase in the 365 days before the cutoff. A year covers one full season cycle,
  so once-a-year Christmas buyers still count. Across the whole dataset, 98.8% of gaps between a
  customer's purchase days are 365 days or less (longer gaps are under-observed in two years of data).
- **Churned:** no kept purchase in the next 90 days. Churn rates by cutoff: 42.4%, 69.0%, 63.2%,
  64.2%, 49.2% (`reports/backtest_windows.csv`).
- **Late cancellations:** the main method (`brief`) follows the assignment and drops an order placed
  before the cutoff but cancelled after it. This uses hindsight, so `known_then`, which uses only what
  was known on the cutoff date, is reported beside it. The results are nearly the same.
  **For real use, choose `known_then`**, because it needs no information from after the cutoff.
- **Short early history:** the first cutoff has only about nine months of data behind it, so its
  365-day features cover less than a year. It is used for training, never for testing.

**The leakage checks** (`tests/test_no_leakage.py`):

| Check | What it changes | What must stay the same |
|---|---|---|
| Features | adds later purchases, including on the cutoff date | every feature |
| Country | adds a later order from another country | the country feature |
| Late cancellation (`known_then`) | adds a cancellation after the cutoff | every feature |
| Labels | adds a purchase or cancellation after the 90 days | the churn label |
| Training | flips outcomes of the test window and later | that window's predictions |
| Windows | compares dates | training windows end before the test date |

## Part C: baseline and model

- **Baseline:** recency rule. Its probability is the past churn rate for customers with similar recency.
- **Model:** L2 logistic regression on nine features, standard settings, no tuning.

| Test window | PR-AUC rule / model | ROC-AUC rule / model | Brier rule / model |
|---|---|---|---|
| 10 Dec 2010 | 0.831 / 0.871 | 0.710 / 0.786 | 0.281 / 0.255 |
| 11 Mar 2011 | 0.789 / 0.811 | 0.715 / 0.766 | 0.207 / 0.183 |
| 10 Jun 2011 | 0.825 / 0.841 | 0.748 / 0.796 | 0.192 / 0.168 |
| 10 Sep 2011 | 0.658 / 0.707 | 0.707 / 0.761 | 0.240 / 0.215 |

- The strongest weight is the number of orders in the last year (`reports/feature_weights.csv`).
  Inputs overlap (recency, order counts and spend move together), so single weights, such as the small
  negative one on recency, should not be read on their own.
- **The probabilities are not reliable in every season.** The model predicted 40% churn for the first
  test window (actual 69%) and 63% for the latest (actual 49%) (`reports/reliability.png`).

## Part D: who to target

- **A, recency:** longest time since last purchase first.
- **B, churn only:** highest churn probability first.
- **C, expected value:** `P(churn) x save rate x margin x spend in last 90 days - cost`, only above zero.

Profit uses who actually left: a targeted leaver is worth `save rate x margin x last-90-day spend`.

**Why A and B lose almost the whole budget:** they pick long-inactive customers, nearly all of whom
spent nothing in the last 90 days. Under the brief's definition of expected spend, saving them is
worth nothing. Much of C's lead comes from this. As a fairer comparison, recency among recent spenders
only earns 4,469, -748, 273 and -1,832, still below C in every window (`reports/policy_results.csv`).

Because the model overstated churn in the latest window, the profit it expected from C's list (about
9,700) was far above the profit measured (about 4,100).

## Stretch

### Calibration (`reports/calibration.csv`)
Platt and isotonic corrections were learned on the latest earlier window. Expected calibration error:

| Test window | Current model | Smaller model, uncorrected | Platt | Isotonic |
|---|---|---|---|---|
| 11 Mar 2011 | 0.066 | 0.208 | 0.083 | 0.084 |
| 10 Jun 2011 | 0.038 | 0.051 | 0.026 | 0.030 |
| 10 Sep 2011 | 0.137 | 0.128 | 0.147 | 0.147 |

Correction did not reliably beat training on the newest data, so the current model is kept. The first
test window has only one earlier window, leaving nothing to calibrate on.

### Uncertainty and break-even
95% bootstrap ranges for C (`reports/profit_intervals.csv`): 16,215 to 25,206; 2,543 to 5,670;
4,667 to 12,408; 2,133 to 6,121. Customers are resampled with replacement, so one can be counted more
than once. The model is not refitted and the save rate is held fixed.

`reports/break_even.png` chooses customers at 25% / 30% and then varies the true values. At 30% margin
the March and September 2011 windows stop making money below a save rate of about 14%.

### Slice audit (`reports/slice_audit.csv`)
- **One-order customers are the weak spot:** ROC-AUC 0.52 to 0.62, close to guessing. One order gives
  the model little to use.
- **Wholesale** (here the top 1% by spend in the 180 days before the cutoff, unlike Part A): only about
  43 customers and very few leavers, so the scores are unreliable. The 1.0 in September rests on 4.
- **UK, international and retail** showed no clear problem.

The 98.8%, about 9,700 and about 14% quoted above are printed by `src/run_readme_figures.py`.

## Limitations and next steps

- The save rate is assumed. Hold back a random group from the offer to measure it.
- No input describes the time of year, so seasonal shifts in churn are missed.
- A customer with no spend in 90 days is valued at zero. A spend model would be better.
- Repeated lines inside a sheet are kept, as they may be genuine.
- Manual entries (code `M`) are excluded, although some may be real sales or refunds.
- Some Part A reconciliation checks are accounting identities, not independent proof.
- The customer table uses the full two years, so it must not be used as model input.

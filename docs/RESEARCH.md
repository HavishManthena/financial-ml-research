# Research notes: Financial ML Research

Evaluate whether predictive models beat simple time-series baselines under chronological validation.

## Methodology
A feature at timestamp t uses only prices observed through t. A horizon-h target is P(t+h)/P(t)-1. Expanding training windows remove h rows before each evaluation block, preventing the latest training target from including test-period prices. Scaling occurs within the ridge pipeline. The three candidate models use fixed hyperparameters and all results are retained. No test result is used to choose parameters.

## Research evidence
- [Gu, Kelly and Xiu (2020), Empirical Asset Pricing via Machine Learning, working paper](https://www.nber.org/papers/w25398). Studies predictive models for cross-sectional expected returns; our one-series experiment is a much smaller problem and does not replicate it.
- [Bailey et al., The Probability of Backtest Overfitting](https://ssrn.com/abstract=2326253). Evaluating many candidates raises selection-bias risk, motivating fixed candidates and reporting negative outcomes.

## Interpretation and failure conditions
Synthetic returns with designed autocorrelation are not evidence of a profitable financial model. Out-of-sample prediction error and sign accuracy do not establish tradability. The experiment lacks shocks, survivorship corrections, spreads and execution. Evaluation blocks are not independent when labels overlap at horizons greater than one. Use nested validation before tuning and a separate final holdout before making performance claims.

## Next experiment
Collect timestamped adjusted prices with point-in-time membership and corporate actions. Compare models on diverse assets under fixed chronological periods, then measure realistic net returns separately.

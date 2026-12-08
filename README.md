# NOVA Prediction Market Research

An offline Python benchmark for short-horizon Bitcoin prediction markets. It compares the probability implied by the two outcome asks with a logistic regression trained on the BTC move since market opening. It measures both forecast quality and simulated execution outcomes.

## Run locally

Requires Python 3.10+ and uses the standard library.

```sh
python3 nova.py generate-demo demo.csv
python3 nova.py backtest demo.csv
python3 -m unittest discover -s tests -v
```

The demo generates 120 **synthetic** markets with seed 42. The count illustrates the workflow. It represents neither market coverage nor project adoption.

## Use your own snapshots

The CSV header must match this order.

```csv
market_id,timestamp,closes_at,resolved_at,outcome_up,btc_open,btc_price,up_ask,up_size,down_ask,down_size
```

All times are integer Unix seconds in UTC. Use one row per market and timestamp. The two asks are the best available purchase prices on each outcome, and sizes are the shares offered at those prices. Use only BTC prices and order-book information available at the row timestamp. Record a constant opening BTC price per market, the winning outcome as 0 or 1, and the time the outcome became known. Use a trusted source for settlement labels, including the venue's treatment of ties. Mix durations only when comparing them jointly is intentional.

## Methodology

1. Pick the latest snapshot at or before the decision cutoff. By default, the cutoff is 60 seconds before close and the snapshot can be up to five seconds old.
2. Split markets chronologically by decision timestamp. Exclude training markets whose outcome was not yet known when the test period began. Standardize features using training data and fit the logistic model once.
3. Score probability forecasts over all test markets with the Brier score. Lower is better.
4. For each model, consider buying the side with the highest estimated edge after fees. Set order arrival from the decision cutoff plus latency. Use the first snapshot at or after arrival, subject to the execution window and the same minimum edge. Limit the fill to displayed size. Mark the position to a settlement payout of one per winning share and zero per losing share.

Fee is a flat fraction of filled premium. The defaults are simulation assumptions. Adjust them for your dataset with `python3 nova.py backtest --help`. Test both fees and latency across several runs to measure sensitivity. The market baseline normalizes the two asks and will typically abstain under positive spreads and fees. Its Brier score is the primary comparison.

The simulator models one purchase per market and holds to settlement with independent order sizing. It does not model an account-level capital constraint, queue priority, multi-level depth, or venue-specific fees. Sparse quotes can make simulated fills misleading. Return on cost is total settled P&L divided by filled premium plus fees. Synthetic results illustrate behavior and provide no evidence of live performance.

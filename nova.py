"""Offline BTC prediction-market research. Python 3.10+."""
import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Quote:
    market_id: str
    timestamp: int
    closes_at: int
    resolved_at: int
    outcome_up: int
    btc_open: float
    btc_price: float
    up_ask: float
    up_size: float
    down_ask: float
    down_size: float

    @property
    def feature(self):
        return math.log(self.btc_price) - math.log(self.btc_open)

    @property
    def market_metadata(self):
        return self.closes_at, self.resolved_at, self.outcome_up, self.btc_open

    def validate(self):
        if not self.market_id.strip() or not 0 <= self.timestamp < self.closes_at <= self.resolved_at:
            raise ValueError("Invalid market ID or timestamps")
        if self.outcome_up not in (0, 1):
            raise ValueError("Outcome must be 0 or 1")
        if not all(math.isfinite(price) and price > 0 for price in (self.btc_open, self.btc_price)):
            raise ValueError("BTC prices must be positive and finite")
        if not all(0 < ask < 1 for ask in (self.up_ask, self.down_ask)):
            raise ValueError("Asks must be strictly between 0 and 1")
        if not all(math.isfinite(size) and size >= 0 for size in (self.up_size, self.down_size)):
            raise ValueError("Sizes must be nonnegative and finite")


COLUMNS = [field.name for field in fields(Quote)]


def load_quotes(path):
    markets = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != COLUMNS:
            raise ValueError("CSV header must be: " + ",".join(COLUMNS))
        for row in reader:
            try:
                quote = Quote(row["market_id"], *(int(row[key]) for key in COLUMNS[1:5]),
                              *(float(row[key]) for key in COLUMNS[5:]))
                quote.validate()
                markets[quote.market_id].append(quote)
            except (ValueError, TypeError) as error:
                raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    for market_id, quotes in markets.items():
        quotes.sort(key=lambda quote: quote.timestamp)
        if len({quote.timestamp for quote in quotes}) != len(quotes):
            raise ValueError(f"{market_id}: duplicate timestamps")
        if any(quote.market_metadata != quotes[0].market_metadata for quote in quotes):
            raise ValueError(f"{market_id}: inconsistent market metadata")
    return markets


def generate_demo(path, count, seed):
    rng = random.Random(seed)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(COLUMNS)
        for index in range(count):
            closes = 1_700_000_000 + (index + 1) * 900
            signal = rng.gauss(0, 0.001)
            outcome = int(signal + rng.gauss(0, 0.0012) > 0)
            for seconds in (75, 60, 58, 57, 30):
                move = signal + rng.gauss(0, 0.00015)
                mid = min(0.94, max(0.06, 0.5 + move * 170 + rng.gauss(0, 0.06)))
                writer.writerow((f"synthetic-{index}", closes - seconds, closes, closes + 2,
                                 outcome, 60000, round(60000 * math.exp(move), 4),
                                 round(mid + 0.015, 4), rng.randint(5, 25),
                                 round(1 - mid + 0.015, 4), rng.randint(5, 25)))


def logistic(value):
    return 1 / (1 + math.exp(-max(-35, min(35, value))))


def fit_logistic(quotes):
    features = [quote.feature for quote in quotes]
    mean = statistics.mean(features)
    scale = statistics.pstdev(features) or 1
    training = [((quote.feature - mean) / scale, quote.outcome_up) for quote in quotes]
    intercept, slope = 0.0, 0.0
    for _ in range(300):
        residuals = [(logistic(intercept + slope * x) - y, x) for x, y in training]
        intercept -= 0.2 * statistics.mean(error for error, _ in residuals)
        slope -= 0.2 * (statistics.mean(error * x for error, x in residuals) + 0.01 * slope)
    return lambda quote: logistic(intercept + slope * ((quote.feature - mean) / scale))


def market_probability(quote):
    return quote.up_ask / (quote.up_ask + quote.down_ask)


def evaluate(decisions, predict, args):
    pnl, brier = 0.0, 0.0
    fills = missing_execution = 0
    total_cost = total_shares = 0.0
    for quote, quotes in decisions:
        probability = predict(quote)
        brier += (probability - quote.outcome_up) ** 2
        candidates = [
            (probability - quote.up_ask * (1 + args.fee), "up", probability),
            (1 - probability - quote.down_ask * (1 + args.fee), "down", 1 - probability),
        ]
        edge, side, chance = max(candidates)
        if edge <= args.min_edge:
            continue
        arrival = quote.closes_at - args.before_close + args.latency
        execution = next((item for item in quotes if item.timestamp >= arrival), None)
        if execution is None or execution.timestamp - arrival > args.execution_window:
            missing_execution += 1
            continue
        ask = getattr(execution, f"{side}_ask")
        size = getattr(execution, f"{side}_size")
        price = ask * (1 + args.fee)
        if chance - price <= args.min_edge or size <= 0:
            continue
        shares = min(args.shares, size)
        cost = shares * price
        wins = quote.outcome_up == int(side == "up")
        pnl += shares * wins - cost
        total_cost += cost
        total_shares += shares
        fills += 1
    return {
        "brier_score": brier / len(decisions),
        "filled_orders": fills,
        "shares_filled": total_shares,
        "missing_execution_quotes": missing_execution,
        "cost": total_cost,
        "settled_pnl": pnl,
        "return_on_cost": pnl / total_cost if total_cost else None,
    }


def backtest(markets, args):
    decisions = []
    for quotes in markets.values():
        cutoff = quotes[0].closes_at - args.before_close
        quote = next((item for item in reversed(quotes) if item.timestamp <= cutoff), None)
        if quote is not None and cutoff - quote.timestamp <= args.quote_age:
            decisions.append((quote, quotes))
    decisions.sort(key=lambda item: (item[0].closes_at, item[0].market_id))
    split = int(len(decisions) * args.train_fraction)
    if not 0 < split < len(decisions):
        raise ValueError("Need more eligible markets for a chronological split")
    first_test_time = decisions[split][0].closes_at - args.before_close
    train = [quote for quote, _ in decisions[:split] if quote.resolved_at < first_test_time]
    if len(train) < 2:
        raise ValueError("Need at least two training markets resolved before the test starts")
    test = decisions[split:]
    return {
        "markets_loaded": len(markets),
        "markets_without_decision_quote": len(markets) - len(decisions),
        "train_markets": len(train),
        "excluded_unresolved_training_markets": split - len(train),
        "test_markets": len(test),
        "first_test_timestamp": first_test_time,
        "settings": {key: value for key, value in vars(args).items() if key not in {"input", "command"}},
        "models": {
            "market_baseline": evaluate(test, market_probability, args),
            "btc_logistic": evaluate(test, fit_logistic(train), args),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("generate-demo")
    demo.add_argument("output", type=Path)
    demo.add_argument("--count", type=int, default=120)
    demo.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("backtest")
    run.add_argument("input", type=Path)
    run.add_argument("--before-close", type=int, default=60)
    run.add_argument("--quote-age", type=int, default=5)
    run.add_argument("--latency", type=int, default=2)
    run.add_argument("--execution-window", type=int, default=3)
    run.add_argument("--train-fraction", type=float, default=0.65)
    run.add_argument("--fee", type=float, default=0.01)
    run.add_argument("--min-edge", type=float, default=0.02)
    run.add_argument("--shares", type=float, default=10)
    args = parser.parse_args()
    try:
        if args.command == "generate-demo":
            if args.count < 1:
                raise ValueError("Count must be positive")
            generate_demo(args.output, args.count, args.seed)
            return
        if (args.before_close <= 0 or min(args.quote_age, args.latency, args.execution_window) < 0
                or not 0 < args.train_fraction < 1 or not 0 <= args.fee <= 1
                or not 0 <= args.min_edge < 1 or not 0 < args.shares < math.inf):
            raise ValueError("Invalid backtest settings")
        print(json.dumps(backtest(load_quotes(args.input), args), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()

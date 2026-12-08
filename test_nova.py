import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from nova import Quote, backtest, evaluate, generate_demo, load_quotes


def settings(**overrides):
    values = dict(before_close=60, quote_age=5, latency=2, execution_window=3,
                  train_fraction=0.65, fee=0.01, min_edge=0.02, shares=10)
    return SimpleNamespace(**(values | overrides))


class ResearchTests(unittest.TestCase):
    def test_demo_splits_and_runs_both_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.csv"
            generate_demo(path, 120, 42)
            result = backtest(load_quotes(path), settings())
        self.assertEqual(result["train_markets"], 78)
        self.assertEqual(result["test_markets"], 42)
        self.assertGreater(result["models"]["btc_logistic"]["filled_orders"], 0)

    def test_execution_uses_cutoff_latency_and_available_depth(self):
        stale_decision = Quote("demo", 35, 100, 101, 1, 100, 101, .60, 10, .44, 10)
        too_early = Quote("demo", 39, 100, 101, 1, 100, 101, .50, 10, .54, 10)
        fill = Quote("demo", 42, 100, 101, 1, 100, 101, .65, 3, .39, 10)
        result = evaluate([(stale_decision, [stale_decision, too_early, fill])],
                          lambda _: .9, settings())
        self.assertEqual(result["shares_filled"], 3)
        self.assertAlmostEqual(result["settled_pnl"], 3 * (1 - .65 * 1.01))

    def test_unresolved_training_labels_are_excluded(self):
        markets = {}
        for index in range(6):
            close = 100 + index * 100
            resolved = 999 if index == 2 else close
            key = str(index)
            markets[key] = [Quote(key, close - 60, close, resolved, index % 2,
                                  100, 101, .52, 10, .52, 10)]
        result = backtest(markets, settings())
        self.assertEqual(result["train_markets"], 2)
        self.assertEqual(result["excluded_unresolved_training_markets"], 1)

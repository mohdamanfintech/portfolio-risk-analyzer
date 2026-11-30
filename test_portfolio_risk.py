import os
import tempfile
import unittest

import numpy as np

import portfolio_risk as pr


class MetricTests(unittest.TestCase):
    def test_daily_returns(self):
        prices = np.array([[100.0], [110.0], [99.0]])
        rets = pr.daily_returns(prices)
        np.testing.assert_allclose(rets.ravel(), [0.10, -0.10])

    def test_max_drawdown(self):
        prices = np.array([[100.0], [120.0], [60.0], [90.0]])
        self.assertAlmostEqual(pr.max_drawdown(prices)[0], -0.5)

    def test_annualized_return_constant_growth(self):
        daily = (1.12) ** (1 / pr.TRADING_DAYS) - 1
        rets = np.full((pr.TRADING_DAYS, 1), daily)
        self.assertAlmostEqual(pr.annualized_return(rets)[0], 0.12, places=6)

    def test_var_positive_for_risky_series(self):
        rng = np.random.default_rng(1)
        rets = rng.normal(0, 0.01, 2000)
        self.assertGreater(pr.historical_var(rets), 0.01)

    def test_weights_validation(self):
        rets = np.zeros((10, 2))
        with self.assertRaises(ValueError):
            pr.portfolio_returns(rets, [0.5, 0.6])
        with self.assertRaises(ValueError):
            pr.portfolio_returns(rets, [1.0])
        with self.assertRaises(ValueError):
            pr.portfolio_returns(rets, [1.5, -0.5])


class DemoAndSearchTests(unittest.TestCase):
    def test_demo_prices_shape_and_repeatable(self):
        t1, p1 = pr.generate_demo_prices(days=100, seed=3)
        t2, p2 = pr.generate_demo_prices(days=100, seed=3)
        self.assertEqual(p1.shape, (100, 4))
        np.testing.assert_array_equal(p1, p2)
        self.assertTrue(np.all(p1 > 0))

    def test_monte_carlo_weights_sum_to_one(self):
        _, prices = pr.generate_demo_prices(days=300)
        rets = pr.daily_returns(prices)
        w, ret, vol, sharpe = pr.monte_carlo_portfolios(rets, n=200)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        self.assertTrue(np.all(vol > 0))

    def test_csv_round_trip(self):
        tickers, prices = pr.generate_demo_prices(days=20)
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("date," + ",".join(tickers) + "\n")
                for i, row in enumerate(prices):
                    f.write(f"day{i}," + ",".join(f"{x:.6f}" for x in row) + "\n")
            t2, p2 = pr.load_prices(path)
        finally:
            os.remove(path)
        self.assertEqual(t2, tickers)
        np.testing.assert_allclose(p2, prices, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from forecast.evaluation import evaluate, predict
from forecast.models import create_sequences
from forecast.sales import DEFAULT_CATEGORY, SHEETS, daily_sales, demo_series, monthly_sales, read_sales


class ForecastTests(unittest.TestCase):
    def test_sales_and_returns(self):
        months = pd.date_range("2021-01-01", periods=36, freq="MS")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sales.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for i, sheet in enumerate(SHEETS):
                    dates = months[i * 6 : i * 6 + 6]
                    serial = (dates[0] - pd.Timestamp("1899-12-30")).days
                    rows = pd.DataFrame({
                        "판매일": [*dates, serial, serial],
                        "구분": ["매출"] * 6 + ["반품", "반품"],
                        "판매수량": [10] * 6 + [2, -1],
                        "중분류": DEFAULT_CATEGORY,
                    })
                    rows.to_excel(writer, sheet_name=sheet, index=False)
            frame = read_sales(path)

        self.assertEqual(daily_sales(frame).loc["2021-01-01"], 7)
        monthly = monthly_sales(frame)[DEFAULT_CATEGORY]
        self.assertTrue(monthly.index.equals(months))
        np.testing.assert_array_equal(monthly, [7, 10, 10, 10, 10, 10] * 6)
        with self.assertRaises(ValueError):
            monthly_sales(frame.loc[frame["판매일"] != months[4]])

    def test_windows(self):
        x, y = create_sequences(np.arange(14).reshape(-1, 1))
        np.testing.assert_array_equal(x, [np.arange(12), np.arange(1, 13)])
        np.testing.assert_array_equal(y, [12, 13])

    @patch("forecast.models.lstm", return_value=np.full(6, 3))
    @patch("forecast.models.arima")
    def test_holdout_and_future(self, arima, lstm):
        def constant(train, horizon, *, seasonal=False):
            return np.full(horizon, 2 if seasonal else 1)

        arima.side_effect = constant
        series = demo_series()
        self.assertEqual(series.name, "연습용")
        self.assertTrue(series.index.equals(pd.date_range("2021-01-01", periods=36, freq="MS")))
        series.iloc[-6:] = [1, 2, 3, 1, 2, 3]
        forecast, scores = evaluate(series, horizon=6)
        self.assertTrue(forecast.index.equals(series.index[-6:]))
        for call in arima.call_args_list + lstm.call_args_list:
            pd.testing.assert_series_equal(call.args[0], series.iloc[:-6])
        self.assertEqual(list(forecast), ["ARIMA", "SARIMA", "LSTM"])
        np.testing.assert_array_equal(forecast, [[1, 2, 3]] * 6)
        for model, mae, mse in [("ARIMA", 1, 5 / 3), ("SARIMA", 2 / 3, 2 / 3), ("LSTM", 1, 5 / 3)]:
            self.assertAlmostEqual(scores.loc[model, "MAE"], mae)
            self.assertAlmostEqual(scores.loc[model, "RMSE"], np.sqrt(mse))

        future = predict(series, horizon=6)
        self.assertTrue(future.index.equals(pd.date_range("2024-01-01", periods=6, freq="MS")))

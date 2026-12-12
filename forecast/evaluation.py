import numpy as np
import pandas as pd

from . import models


def _check_months(series, horizon):
    if horizon < 1:
        raise ValueError("예측 기간은 한 달 이상이어야 합니다.")
    if not isinstance(series.index, pd.DatetimeIndex) or series.empty:
        raise ValueError("월별 판매량의 인덱스에 날짜가 필요합니다.")
    months = pd.date_range(series.index[0], periods=len(series), freq="MS")
    if not series.index.equals(months) or not np.isfinite(series).all():
        raise ValueError("월별 판매량에 누락된 달이나 중복된 달이 있는지 확인하세요.")


def predict(train, horizon=6):
    _check_months(train, horizon)
    if len(train) < 30:
        raise ValueError("학습용 월별 판매량이 30개월 이상 필요합니다.")
    dates = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq="MS")
    forecast = pd.DataFrame({
        "ARIMA": models.arima(train, horizon),
        "SARIMA": models.arima(train, horizon, seasonal=True),
        "LSTM": models.lstm(train, horizon),
    }, index=dates)
    if not np.isfinite(forecast.to_numpy()).all():
        raise ValueError("예측값에 무한대나 결측값이 있습니다.")
    return forecast


def evaluate(series, horizon=6):
    _check_months(series, horizon)
    train, actual = series.iloc[:-horizon], series.iloc[-horizon:]
    forecast = predict(train, horizon)
    errors = forecast.sub(actual, axis="index")
    scores = pd.DataFrame({
        "MAE": errors.abs().mean(),
        "RMSE": np.sqrt(errors.pow(2).mean()),
    })
    return forecast, scores

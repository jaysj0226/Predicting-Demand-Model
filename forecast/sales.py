"""2021~2023년 반기별 거래 내역에서 반품을 뺀 수량을 집계한다."""

import numpy as np
import pandas as pd

DEFAULT_CATEGORY = "라면,통조림,상온즉석"
CATEGORIES = [DEFAULT_CATEGORY, "생수,음료,건강", "과자,씨리얼,초코릿,빵류", "화장지류"]
SHEETS = [f"{year}_{half}" for year in range(2021, 2024) for half in ("01~06", "07~12")]
MONTHS = pd.date_range("2021-01-01", periods=36, freq="MS", name="판매일")


def _dates(values):
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.normalize()
    # 엑셀 일련번호와 이미 날짜로 저장된 셀이 한 열에 섞이기도 한다.
    serial = pd.to_numeric(values, errors="coerce")
    dates = pd.to_datetime(serial, unit="D", origin="1899-12-30", errors="coerce")
    other = serial.isna()
    if other.any():
        dates.loc[other] = pd.to_datetime(values[other], format="mixed", errors="coerce")
    return dates.dt.normalize()


def read_sales(path):
    columns = ["판매일", "중분류", "구분", "판매수량"]
    parts = []
    with pd.ExcelFile(path) as book:
        missing = [name for name in SHEETS if name not in book.sheet_names]
        if missing:
            raise ValueError(f"빠진 시트가 있습니다. {', '.join(missing)}")
        for name in SHEETS:
            frame = book.parse(name, usecols=columns)
            frame = frame.loc[frame["중분류"].isin(CATEGORIES)].copy()
            if frame.empty or not frame["구분"].isin(["매출", "반품"]).all():
                raise ValueError(f"{name} 시트의 중분류와 매출·반품 구분을 확인하세요.")
            frame["판매일"] = _dates(frame["판매일"])
            start = pd.Timestamp(int(name[:4]), int(name[5:7]), 1)
            if not frame["판매일"].between(start, start + pd.DateOffset(months=6), inclusive="left").all():
                raise ValueError(f"{name} 시트에 해당 반기의 날짜로 읽을 수 없는 판매일이 있습니다.")
            units = pd.to_numeric(frame["판매수량"], errors="coerce")
            if not np.isfinite(units).all():
                raise ValueError(f"{name} 시트에 비어 있거나 숫자가 아닌 판매수량이 있습니다.")
            frame["순판매량"] = units.mask(frame["구분"] == "반품", -units.abs())
            parts.append(frame[["판매일", "중분류", "순판매량"]])
    return pd.concat(parts, ignore_index=True)


def daily_sales(frame, category=DEFAULT_CATEGORY):
    rows = frame.loc[frame["중분류"] == category]
    return rows.groupby("판매일")["순판매량"].sum()


def monthly_sales(frame):
    """비교 품목에 거래 기록이 없는 달은 결측으로 남긴다."""
    totals = frame.groupby([pd.Grouper(key="판매일", freq="MS"), "중분류"])["순판매량"].sum(min_count=1)
    table = totals.unstack().reindex(MONTHS)
    if DEFAULT_CATEGORY not in table or table[DEFAULT_CATEGORY].isna().any():
        raise ValueError(f"{DEFAULT_CATEGORY}의 월별 거래 기록이 빠졌습니다.")
    return table[[category for category in CATEGORIES if category in table]]


def demo_series():
    """실제 거래와 무관하게 만든 월별 수량이다."""
    t = np.arange(len(MONTHS))
    noise = np.random.default_rng(42).normal(0, 8, len(t))
    units = 200 + 2 * t + 30 * np.sin(2 * np.pi * t / 12) + noise
    return pd.Series(units.round(), index=MONTHS, name="연습용")

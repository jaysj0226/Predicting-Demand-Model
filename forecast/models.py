import numpy as np
from sklearn.preprocessing import MinMaxScaler


def arima(train, horizon, *, seasonal=False):
    from pmdarima import auto_arima

    # 월별 관측치가 적어 계절 차분은 1회로 고정하고 차수 탐색 범위를 줄였다.
    model = auto_arima(
        np.asarray(train, dtype=float),
        seasonal=seasonal, m=12 if seasonal else 1, D=1 if seasonal else 0,
        start_p=0, start_q=0, max_p=2, max_q=2,
        start_P=0, start_Q=0, max_P=1, max_Q=1,
        stepwise=True,
    )
    return model.predict(n_periods=horizon)


def create_sequences(series, window=12):
    values = np.asarray(series).reshape(-1)
    if window < 1 or len(values) <= window:
        raise ValueError("입력 구간 뒤에 예측할 달이 한 달 이상 필요합니다.")
    rows = np.lib.stride_tricks.sliding_window_view(values, window + 1)
    return rows[:, :-1], rows[:, -1]


def lstm(train, horizon):
    from tensorflow import keras

    keras.utils.set_random_seed(42)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(np.asarray(train).reshape(-1, 1))
    window = 12
    x, y = create_sequences(scaled, window)
    model = keras.Sequential([
        keras.Input(shape=(window, 1)),
        keras.layers.LSTM(50, return_sequences=True),
        keras.layers.LSTM(50),
        keras.layers.Dense(25),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(x[:, :, None], y, batch_size=1, epochs=20, verbose=0)

    # 두 번째 달부터는 직전 달의 예측값을 입력에 넣는다.
    history = scaled[-window:, 0].tolist()
    for _ in range(horizon):
        last_year = np.array(history[-window:]).reshape(1, window, 1)
        history.append(float(model(last_year, training=False).numpy()[0, 0]))
    return scaler.inverse_transform(np.array(history[window:]).reshape(-1, 1)).ravel()

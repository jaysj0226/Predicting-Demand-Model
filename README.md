# 월별 판매량 예측

라면과 통조림, 상온 즉석식품은 다음 반기에 얼마나 팔릴까? 2021년부터 2023년까지의 거래 내역에서 세 품목이 묶인 중분류 하나를 골라 월별 판매량을 예측했다.

[Colab에서 열기](https://colab.research.google.com/github/jaysj0226/Predicting-Demand-Model/blob/main/Predicting_model_one.ipynb) · [노트북 보기](Predicting_model_one.ipynb)

## 같은 여섯 달을 예측해 보기

처음에는 데이터를 8 대 2로 나눴다. 그런데 LSTM은 앞선 12개월을 한 묶음으로 만들어 놓고 나눴더니, 검증에 쓸 수 있는 달이 5개월만 남았다. ARIMA와 SARIMA는 8개월이었다.

지금은 세 모델 모두 2023년 6월까지만 보고 7월부터 12월까지 예측한다. 월별 실제 수량과 예측값을 한 그래프에 그리고, 평균 절대 오차(MAE)와 평균 제곱 오차의 제곱근(RMSE)를 판매 개수 단위로 비교한다.

- **ARIMA와 SARIMA**는 학습 기간 안에서 차수를 고른다. SARIMA는 12개월을 한 주기로 놓고 전년 같은 달과의 차이를 쓴다.
- **LSTM**은 직전 12개월로 다음 한 달을 예측한다. 예를 들어 8월을 예측할 때는 7월에 예측한 값을 쓴다. 수량의 최솟값과 최댓값도 학습 기간에서만 구한다.

평가가 끝나면 36개월 전체로 다시 학습해 2024년 상반기를 예측한다. 이 여섯 달은 오차 계산에 쓰지 않는다.

## 실행

Colab에서 위부터 차례로 실행하면 **가상 판매량 36개월치**로 그래프와 오차 표를 볼 수 있다. 여기서 나오는 숫자는 실제 매장의 예측 성적이 아니다.

로컬에서는 Python 3.11 환경에서 다음과 같이 실행한다.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

노트북을 열지 않고 모델을 비교할 때는 저장소 폴더에서 아래 코드를 실행하면 된다.

```python
from forecast.sales import demo_series
from forecast.evaluation import evaluate, predict

sales = demo_series()
estimates, scores = evaluate(sales)
print(scores)
print(predict(sales))
```

## 엑셀로 실행하려면

원본 엑셀은 공개하지 않는다. 같은 형식의 파일이 있으면 노트북의 `workbook = None`을 `workbook = "data_number_one.xlsx"`로 바꾸고 파일 경로를 맞춘다.

- 시트는 2021년부터 2023년까지 반기별로 여섯 개다. 한 해의 시트 이름은 `2021_01~06`, `2021_07~12` 형식이다.
- 읽는 열은 `판매일`, `중분류`, `구분`, `판매수량` 네 개다. 판매일은 엑셀 날짜나 일련번호로 읽는다.
- `라면,통조림,상온즉석`의 매출 수량에서 반품 수량을 뺀다. 10개가 팔리고 2개가 돌아오면 반품이 2든 −2든 그날의 순판매량은 8개다.

[판매 내역 집계](forecast/sales.py) · [모델별 학습과 예측](forecast/models.py) · [평가 기간과 오차 계산](forecast/evaluation.py) · [테스트](test_forecast.py)

*ARIMA, SARIMA and LSTM forecast the same six months of net sales. The notebook runs on synthetic data by default.*

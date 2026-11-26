# Stock-Predictor

Autoregressive **polynomial regression** for forecasting Apple's daily high price, with the least-squares solver implemented from scratch in NumPy.

## Approach

- **Data:** about 2,500 daily OHLCV records for Apple (2013 to Sep 2023), cleaned and sorted chronologically.
- **Features:** lagged values of the High price (`lag_time`) expanded with polynomial terms (`polynomial_func`).
- **Model:** ordinary least squares via the normal equations, `w = (XᵀX)⁻¹Xᵀy`, written directly in NumPy rather than calling a library regressor.
- **Evaluation:** chronological split, trained on data before 2023 and tested on 2023, so there is no look-ahead.
- **Experiments:** sweeps over lag order and polynomial degree, plus a lag × degree error surface.

## Findings

Next-day forecasts on the 2023 test set have an RMSE of about **$2.2 (roughly 1.3% of the ~$170 average price)**. Increasing the lag order or polynomial degree did not improve on this and mostly added variance, which is consistent with daily prices behaving close to a random walk. Model complexity is the wrong lever here; richer signals would be needed to do better.

## Usage

```bash
pip install numpy pandas matplotlib openpyxl
python stock_prediction.py
```

## Future work

Add a naive and moving-average baseline to the script, regularised (ridge) regression for the high-degree models, walk-forward validation, and exogenous features such as volume and market indices.

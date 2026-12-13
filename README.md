# ETF Volatility Forecast

This project asks whether information available at the end of the current trading week can predict an ETF’s annualized realized volatility over the following five trading days.

**[Open the Streamlit dashboard](https://mlpredictionproject-o5reardngkrkmkwglcwqmv.streamlit.app/)**

**Youtube Link:** https://youtu.be/9AL8cfPN8Fw 

## Data

The dataset contains adjusted daily price and volume data for 14 ETFs from Yahoo Finance, beginning in January 2010. I converted the daily data into a weekly ETF panel and created predictors using only information available at the time of each forecast.

## Modeling

I compared three approaches:

- A persistence benchmark
- Ridge regression
- Gradient boosting

I used a time-based train/test split and time-series cross-validation. Ridge was selected because it performed consistently and was simpler than gradient boosting.

## Results

Ridge achieved a held-out test MAE of **0.0523**, or approximately **5.2 percentage points of annualized volatility**. This was a **19.7% improvement** over the persistence benchmark.

The model’s block-bootstrap 95% MAE interval was **0.0464 to 0.0608**. The five-day trading range was the most important predictive feature.

These results are predictive, not causal. The model may perform poorly after a market-regime shift, so forecast error and prediction-interval coverage should be monitored.

## Dashboard

The dashboard allows users to change the ETF and recent market conditions. It updates the volatility forecast, measured 90% prediction interval, and sensitivity chart.

## Repository Contents

- `ECON3916_FP.ipynb` — data preparation, EDA, modeling, and evaluation
- `app.py` — Streamlit dashboard
- `model.pkl` — fitted Ridge model
- `app_numbers.json` — dashboard inputs and model-performance values
- `requirements.txt` — required Python packages
- `data/` — weekly modeling dataset
- `figures/` — project figures

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

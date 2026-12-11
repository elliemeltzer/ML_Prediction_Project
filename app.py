import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ETF Volatility Forecast",
    layout="wide"
)

st.title("ETF Next-Week Volatility Forecast")
st.markdown(
    "A scenario tool for multi-asset portfolio managers estimating "
    "annualized ETF volatility over the next five trading days."
)


@st.cache_resource
def load_files():
    model = joblib.load(BASE_DIR / "model.pkl")

    with (BASE_DIR / "app_numbers.json").open() as file:
        numbers = json.load(file)

    return model, numbers


model, nums = load_files()


def percent_slider(feature, label):
    values = nums["bounds"][feature]
    low = values["low"] * 100
    high = values["high"] * 100
    default = values["default"] * 100
    step = max((high - low) / 100, 0.01)

    selected = st.sidebar.slider(
        label,
        min_value=float(low),
        max_value=float(high),
        value=float(default),
        step=float(step),
        format="%.2f%%"
    )
    return selected / 100


st.sidebar.header("ETF Scenario")

default_ticker = (
    nums["tickers"].index("SPY")
    if "SPY" in nums["tickers"]
    else 0
)

st.sidebar.caption(
    "Adjust recent market conditions to see how the forecast "
    "and uncertainty range change."
)

ticker = st.sidebar.selectbox(
    "ETF",
    nums["tickers"],
    index=default_ticker
)

range_5d = percent_slider(
    "range_5d",
    "Average five-day trading range"
)
rv_20d = percent_slider(
    "rv_20d",
    "20-day realized volatility"
)
rv_5d = percent_slider(
    "rv_5d",
    "Five-day realized volatility"
)
rv_60d = percent_slider(
    "rv_60d",
    "60-day realized volatility"
)
return_5d = percent_slider(
    "return_5d",
    "Five-day return"
)
drawdown_60d = percent_slider(
    "drawdown_60d",
    "60-day drawdown"
)

# Begin with median values for features not controlled by the user.
row = dict(nums["defaults"])
row.update({
    "range_5d": range_5d,
    "rv_20d": rv_20d,
    "rv_5d": rv_5d,
    "rv_60d": rv_60d,
    "return_5d": return_5d,
    "drawdown_60d": drawdown_60d
})

# Set the selected ETF's one-hot indicator.
for column in nums["columns"]:
    if column.startswith("ticker_"):
        row[column] = 0.0

row[f"ticker_{ticker}"] = 1.0

scenario = pd.DataFrame([row])[nums["columns"]]

prediction = max(float(model.predict(scenario)[0]), 0)
lower = prediction * nums["low_factor"]
upper = prediction * nums["high_factor"]

c1, c2, c3 = st.columns(3)
c1.metric("Forecast", f"{prediction:.1%}")
c2.metric("90% interval", f"{lower:.1%} to {upper:.1%}")
c3.metric("Held-out MAE", f"{nums['test_mae']:.1%}")

st.caption(
    f"The interval covered {nums['coverage']:.1%} of later held-out outcomes. "
    "It represents typical forecast error, not certainty about future markets."
)

st.subheader("Sensitivity to the Recent Trading Range")

range_bounds = nums["bounds"]["range_5d"]
grid = np.linspace(
    range_bounds["low"],
    range_bounds["high"],
    80
)

grid_rows = []

for value in grid:
    grid_row = dict(row)
    grid_row["range_5d"] = value
    grid_rows.append(grid_row)

grid_data = pd.DataFrame(grid_rows)[nums["columns"]]
grid_prediction = np.maximum(model.predict(grid_data), 0)

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.fill_between(
    grid,
    grid_prediction * nums["low_factor"],
    grid_prediction * nums["high_factor"],
    color="steelblue",
    alpha=0.20,
    label="90% prediction interval"
)
ax.plot(
    grid,
    grid_prediction,
    color="navy",
    label="Ridge forecast"
)
ax.axvline(
    range_5d,
    color="firebrick",
    linestyle="--",
    label="Selected scenario"
)

ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel("Average five-day trading range")
ax.set_ylabel("Forecast annualized volatility")
ax.legend()
plt.tight_layout()

st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.info(
    "Use this forecast as an input to position sizing and risk limits, "
    "not as a standalone trading signal. Consider the upper end of the "
    "interval when market conditions are changing rapidly."
)

with st.expander("Model performance and limitations"):
    st.write(
        f"Ridge reduced test MAE by "
        f"{nums['improvement_vs_persistence']:.1%} relative to persistence."
    )
    st.write(
        f"Its block-bootstrap 95% MAE interval was "
        f"{nums['mae_ci_low']:.1%} to {nums['mae_ci_high']:.1%}."
    )
    st.write(
        "The model may perform poorly after a market-regime shift. "
        "Monitor rolling MAE and prediction-interval coverage."
    )
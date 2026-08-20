"""
Codveda Data Analytics Internship
Level 2 - Task 2: Time Series Analysis
Dataset: US Stock Prices (2014-2017)
Stock analyzed: AAPL (Apple Inc.)
"""

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# -----------------------------------------------------------
# 1. Load the dataset and isolate one stock (AAPL)
# -----------------------------------------------------------
df = pd.read_csv("2__Stock_Prices_Data_Set.csv")

aapl = df[df["symbol"] == "AAPL"].copy()
aapl["date"] = pd.to_datetime(aapl["date"])
aapl = aapl.sort_values("date").set_index("date")

print("AAPL data shape:", aapl.shape)
print(aapl.head())

# -----------------------------------------------------------
# 2. Plot time-series data and identify patterns
# -----------------------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(aapl.index, aapl["close"], color="steelblue")
plt.title("AAPL Closing Price (2014-2017)")
plt.xlabel("Date")
plt.ylabel("Closing Price ($)")
plt.tight_layout()
plt.savefig("aapl_price_trend.png", dpi=150)
plt.close()

# -----------------------------------------------------------
# 3. Decompose the series into trend, seasonality, residuals
#    Using a business-day frequency and a ~1 year (252 trading
#    days) seasonal period.
# -----------------------------------------------------------
close_series = aapl["close"].asfreq("B")          # business-day frequency
close_series = close_series.interpolate()          # fill gaps (holidays)

decomposition = seasonal_decompose(close_series, model="additive", period=252)

fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.tight_layout()
plt.savefig("aapl_decomposition.png", dpi=150)
plt.close()

# -----------------------------------------------------------
# 4. Moving average smoothing
# -----------------------------------------------------------
aapl["MA_30"] = aapl["close"].rolling(window=30).mean()
aapl["MA_90"] = aapl["close"].rolling(window=90).mean()

plt.figure(figsize=(12, 5))
plt.plot(aapl.index, aapl["close"], label="Daily Close", alpha=0.4)
plt.plot(aapl.index, aapl["MA_30"], label="30-day Moving Average", linewidth=2)
plt.plot(aapl.index, aapl["MA_90"], label="90-day Moving Average", linewidth=2)
plt.title("AAPL Closing Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.legend()
plt.tight_layout()
plt.savefig("aapl_moving_averages.png", dpi=150)
plt.close()

print("\nTime series analysis complete.")
print("Files saved: aapl_price_trend.png, aapl_decomposition.png, "
      "aapl_moving_averages.png")

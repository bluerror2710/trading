#!/usr/bin/env python3
"""
BTC-EUR daily model structure used in the latest run.
Model: Persistence baseline (y_hat[t] = y[t-1])
Why: strongest out-of-sample generalization for non-stationary price series.
"""

import numpy as np
import pandas as pd
import yfinance as yf


def nse(obs, sim):
    obs = np.asarray(obs)
    sim = np.asarray(sim)
    den = np.sum((obs - np.mean(obs)) ** 2)
    return np.nan if den == 0 else 1 - (np.sum((obs - sim) ** 2) / den)


def kge(obs, sim):
    obs = np.asarray(obs)
    sim = np.asarray(sim)
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim, ddof=1) / np.std(obs, ddof=1)
    beta = np.mean(sim) / np.mean(obs)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def load_series(symbol="BTC-EUR", period="8y"):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    close = df["Close"].iloc[:, 0] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    # Daily index + interpolation to keep regular spacing
    close = close.dropna().asfreq("D").interpolate("time")
    return close


def persistence_forecast(series: pd.Series):
    # y_hat[t] = y[t-1]
    pred = series.shift(1)
    out = pd.DataFrame({"y": series, "yhat": pred}).dropna()
    return out


def split_70_15_15(df: pd.DataFrame):
    n = len(df)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)
    train = df.iloc[:tr_end]
    val = df.iloc[tr_end:va_end]
    test = df.iloc[va_end:]
    return train, val, test


def evaluate(split_df: pd.DataFrame):
    return {
        "NSE": float(nse(split_df["y"], split_df["yhat"])),
        "KGE": float(kge(split_df["y"], split_df["yhat"])),
    }


def main():
    series = load_series()
    data = persistence_forecast(series)

    train, val, test = split_70_15_15(data)

    m_train = evaluate(train)
    m_val = evaluate(val)
    m_test = evaluate(test)

    print("Model structure:")
    print("  Input: daily adjusted close BTC-EUR")
    print("  Forecast rule: y_hat[t] = y[t-1] (persistence)")
    print("  Split: 70% train / 15% validation / 15% test")
    print("\nMetrics:")
    print(f"  Train NSE/KGE: {m_train['NSE']:.4f} / {m_train['KGE']:.4f}")
    print(f"  Val   NSE/KGE: {m_val['NSE']:.4f} / {m_val['KGE']:.4f}")
    print(f"  Test  NSE/KGE: {m_test['NSE']:.4f} / {m_test['KGE']:.4f}")


if __name__ == "__main__":
    main()

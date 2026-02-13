#!/usr/bin/env python3
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error


def nse(obs, sim):
    obs = np.asarray(obs); sim = np.asarray(sim)
    den = np.sum((obs - np.mean(obs)) ** 2)
    return np.nan if den == 0 else 1 - (np.sum((obs - sim) ** 2) / den)


def kge(obs, sim):
    obs = np.asarray(obs); sim = np.asarray(sim)
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim, ddof=1) / np.std(obs, ddof=1)
    beta = np.mean(sim) / np.mean(obs)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def build_dataset(series: pd.Series):
    ret = series.pct_change()
    X = pd.DataFrame(index=series.index)
    for l in [1, 2, 3, 5, 7, 14, 21, 30]:
        X[f"ret_lag_{l}"] = ret.shift(l)
    X["vol7"] = ret.rolling(7).std().shift(1)
    X["vol21"] = ret.rolling(21).std().shift(1)
    X["dow"] = X.index.dayofweek
    X["month"] = X.index.month

    # target is next-day return
    y_ret = ret.shift(-1)

    D = pd.concat([X, y_ret.rename("y_ret"), series.rename("price_t")], axis=1).dropna()
    return D


def main():
    df = yf.download("BTC-EUR", period="10y", interval="1d", auto_adjust=True, progress=False)
    close = df["Close"].iloc[:, 0] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    close = close.dropna().asfreq("D").interpolate("time")

    D = build_dataset(close)
    X = D.drop(columns=["y_ret", "price_t"])
    y = D["y_ret"]
    p = D["price_t"]

    n = len(D)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)

    X_tr, X_va, X_te = X.iloc[:tr_end], X.iloc[tr_end:va_end], X.iloc[va_end:]
    y_tr, y_va, y_te = y.iloc[:tr_end], y.iloc[tr_end:va_end], y.iloc[va_end:]
    p_tr, p_va, p_te = p.iloc[:tr_end], p.iloc[tr_end:va_end], p.iloc[va_end:]

    # walk-forward CV for alpha tuning
    alphas = [1e-5, 3e-5, 1e-4, 3e-4]
    tscv = TimeSeriesSplit(n_splits=5)
    best_alpha, best_rmse = None, 1e18

    for alpha in alphas:
        rmses = []
        for tri, vai in tscv.split(X_tr):
            Xt, Xv = X_tr.iloc[tri], X_tr.iloc[vai]
            yt, yv = y_tr.iloc[tri], y_tr.iloc[vai]
            m = SGDRegressor(
                loss="huber",
                penalty="l2",
                alpha=alpha,
                early_stopping=True,
                validation_fraction=0.2,
                n_iter_no_change=15,
                max_iter=3000,
                random_state=42,
            )
            m.fit(Xt, yt)
            pred = m.predict(Xv)
            rmses.append(np.sqrt(mean_squared_error(yv, pred)))
        rmse = float(np.mean(rmses))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha

    final = SGDRegressor(
        loss="huber",
        penalty="l2",
        alpha=best_alpha,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=4000,
        random_state=42,
    )
    final.fit(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))

    pred_ret_tr = final.predict(X_tr)
    pred_ret_va = final.predict(X_va)
    pred_ret_te = final.predict(X_te)

    # convert predicted returns to predicted next-day prices
    pred_price_tr = p_tr.values * (1 + pred_ret_tr)
    pred_price_va = p_va.values * (1 + pred_ret_va)
    pred_price_te = p_te.values * (1 + pred_ret_te)

    obs_price_tr = close.loc[p_tr.index + pd.Timedelta(days=1)].values
    obs_price_va = close.loc[p_va.index + pd.Timedelta(days=1)].values
    obs_price_te = close.loc[p_te.index + pd.Timedelta(days=1)].values

    m_tr = (nse(obs_price_tr, pred_price_tr), kge(obs_price_tr, pred_price_tr))
    m_va = (nse(obs_price_va, pred_price_va), kge(obs_price_va, pred_price_va))
    m_te = (nse(obs_price_te, pred_price_te), kge(obs_price_te, pred_price_te))

    idx_all = np.concatenate([p_tr.index.values, p_va.index.values, p_te.index.values])
    pred_all = np.concatenate([pred_price_tr, pred_price_va, pred_price_te])
    obs_all = close.loc[pd.to_datetime(idx_all) + pd.Timedelta(days=1)]

    plt.figure(figsize=(12, 6))
    plt.plot(obs_all.index, obs_all.values, label="Observed next-day price", lw=1.2)
    plt.plot(obs_all.index, pred_all, label="Predicted (SGD real model)", lw=1.2)
    plt.axvline(obs_all.index[len(pred_price_tr)], color="gray", ls="--", alpha=0.7)
    plt.axvline(obs_all.index[len(pred_price_tr) + len(pred_price_va)], color="gray", ls="--", alpha=0.7)
    txt = (
        f"CV RMSE (return): {best_rmse:.5f}\n"
        f"Best alpha: {best_alpha}\n"
        f"Train NSE/KGE: {m_tr[0]:.3f}/{m_tr[1]:.3f}\n"
        f"Val NSE/KGE:   {m_va[0]:.3f}/{m_va[1]:.3f}\n"
        f"Test NSE/KGE:  {m_te[0]:.3f}/{m_te[1]:.3f}"
    )
    plt.gca().text(0.02, 0.98, txt, transform=plt.gca().transAxes, va="top", bbox=dict(fc="white", alpha=0.88))
    plt.title("BTC-EUR Daily Real Model (Walk-forward CV + Early Stopping)")
    plt.xlabel("Date")
    plt.ylabel("Price (EUR)")
    plt.legend()
    plt.tight_layout()
    out = "btc_real_model_sgd.png"
    plt.savefig(out, dpi=170)

    print("BEST_ALPHA", best_alpha)
    print("TRAIN", m_tr)
    print("VAL", m_va)
    print("TEST", m_te)
    print("PLOT", out)


if __name__ == "__main__":
    main()

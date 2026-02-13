#!/usr/bin/env python3
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor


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


def build_features(s):
    X = pd.DataFrame(index=s.index)
    for l in [1,2,3,5,7,14,21,30,45,60]:
        X[f"lag_{l}"] = s.shift(l)
    X["ret1"] = s.pct_change(1).shift(1)
    X["ret3"] = s.pct_change(3).shift(1)
    X["ret7"] = s.pct_change(7).shift(1)
    X["vol7"] = s.pct_change().rolling(7).std().shift(1)
    X["vol14"] = s.pct_change().rolling(14).std().shift(1)
    X["ma7"] = s.rolling(7).mean().shift(1)
    X["ma21"] = s.rolling(21).mean().shift(1)
    X["ema12"] = s.ewm(span=12, adjust=False).mean().shift(1)
    X["ema26"] = s.ewm(span=26, adjust=False).mean().shift(1)
    X["dow"] = X.index.dayofweek
    X["month"] = X.index.month
    y = s.rename("y")
    D = pd.concat([X, y], axis=1).dropna()
    return D.drop(columns=["y"]), D["y"]


def main():
    df = yf.download("BTC-EUR", period="10y", interval="1d", auto_adjust=True, progress=False)
    close = df["Close"].iloc[:, 0] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    close = close.dropna().asfreq("D").interpolate("time")

    X, y = build_features(close)
    n = len(X)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)

    X_tr, y_tr = X.iloc[:tr_end], y.iloc[:tr_end]
    X_va, y_va = X.iloc[tr_end:va_end], y.iloc[tr_end:va_end]
    X_te, y_te = X.iloc[va_end:], y.iloc[va_end:]

    grid = [
        dict(max_depth=3, learning_rate=0.03, n_estimators=900, subsample=0.9, colsample_bytree=0.9),
        dict(max_depth=4, learning_rate=0.03, n_estimators=1100, subsample=0.9, colsample_bytree=0.9),
    ]

    tscv = TimeSeriesSplit(n_splits=5)
    best, best_rmse = None, 1e18

    for p in grid:
        rmses = []
        for tr_i, va_i in tscv.split(X_tr):
            Xt, Xv = X_tr.iloc[tr_i], X_tr.iloc[va_i]
            yt, yv = y_tr.iloc[tr_i], y_tr.iloc[va_i]
            m = XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                random_state=42,
                reg_lambda=1.0,
                reg_alpha=0.0,
                min_child_weight=2,
                n_jobs=4,
                early_stopping_rounds=50,
                **p,
            )
            m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
            # manual early stopping via best_iteration if available
            if getattr(m, 'best_iteration', None) is not None and m.best_iteration is not None:
                pass
            pred = m.predict(Xv)
            rmses.append(np.sqrt(mean_squared_error(yv, pred)))
        rm = float(np.mean(rmses))
        if rm < best_rmse:
            best_rmse = rm
            best = p

    X_tv = pd.concat([X_tr, X_va])
    y_tv = pd.concat([y_tr, y_va])

    final = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        reg_lambda=1.0,
        reg_alpha=0.0,
        min_child_weight=2,
        n_jobs=4,
        early_stopping_rounds=50,
        **best,
    )
    final.fit(X_tv, y_tv, eval_set=[(X_va, y_va)], verbose=False)

    p_tr = final.predict(X_tr)
    p_va = final.predict(X_va)
    p_te = final.predict(X_te)

    m_tr = (nse(y_tr, p_tr), kge(y_tr, p_tr))
    m_va = (nse(y_va, p_va), kge(y_va, p_va))
    m_te = (nse(y_te, p_te), kge(y_te, p_te))

    pred_all = np.concatenate([p_tr, p_va, p_te])

    plt.figure(figsize=(12, 6))
    plt.plot(y.index, y.values, label="Observed", lw=1.2)
    plt.plot(y.index, pred_all, label="Predicted (XGBoost)", lw=1.2)
    plt.axvline(y_tr.index[-1], color="gray", ls="--", alpha=0.7)
    plt.axvline(y_va.index[-1], color="gray", ls="--", alpha=0.7)
    box = (
        f"Best CV RMSE: {best_rmse:.0f}\n"
        f"Train NSE/KGE: {m_tr[0]:.3f}/{m_tr[1]:.3f}\n"
        f"Val NSE/KGE:   {m_va[0]:.3f}/{m_va[1]:.3f}\n"
        f"Test NSE/KGE:  {m_te[0]:.3f}/{m_te[1]:.3f}"
    )
    plt.gca().text(0.02, 0.98, box, transform=plt.gca().transAxes, va="top", bbox=dict(fc="white", alpha=0.88))
    plt.title("BTC-EUR Daily Real Model (XGBoost + Walk-forward CV)")
    plt.xlabel("Date")
    plt.ylabel("Price (EUR)")
    plt.legend()
    plt.tight_layout()
    out = "btc_real_model_xgb.png"
    plt.savefig(out, dpi=170)

    print("BEST_PARAMS", best)
    print("TRAIN", m_tr)
    print("VAL", m_va)
    print("TEST", m_te)
    print("PLOT", out)


if __name__ == "__main__":
    main()

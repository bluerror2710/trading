#!/usr/bin/env python3
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOOKBACK=90
HORIZON=7


def nse(obs, sim):
    obs=np.asarray(obs); sim=np.asarray(sim)
    den=np.sum((obs-np.mean(obs))**2)
    return np.nan if den==0 else 1-(np.sum((obs-sim)**2)/den)


def kge(obs, sim):
    obs=np.asarray(obs); sim=np.asarray(sim)
    r=np.corrcoef(obs,sim)[0,1]
    a=np.std(sim,ddof=1)/np.std(obs,ddof=1)
    b=np.mean(sim)/np.mean(obs)
    return 1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)


def make_xy(series):
    v=series.values.astype(float)
    X,y,t=[],[],[]
    for i in range(LOOKBACK, len(v)-HORIZON+1):
        X.append(v[i-LOOKBACK:i])
        y.append(v[i+HORIZON-1])  # direct t+7
        t.append(series.index[i+HORIZON-1])
    return np.array(X), np.array(y), pd.to_datetime(t)


def main():
    df=yf.download('BTC-EUR', period='10y', interval='1d', auto_adjust=True, progress=False)
    close=df['Close'].iloc[:,0] if isinstance(df.columns,pd.MultiIndex) else df['Close']
    close=close.dropna().asfreq('D').interpolate('time')

    X,y,t=make_xy(close)
    n=len(X); tr=int(n*0.7); va=int(n*0.85)
    Xtr,Xva,Xte=X[:tr],X[tr:va],X[va:]
    ytr,yva,yte=y[:tr],y[tr:va],y[va:]
    ttr,tva,tte=t[:tr],t[tr:va],t[va:]

    model=Pipeline([
        ('scaler',StandardScaler()),
        ('mlp',MLPRegressor(
            hidden_layer_sizes=(128,64),
            activation='relu',
            solver='adam',
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
        ))
    ])
    model.fit(np.vstack([Xtr,Xva]), np.concatenate([ytr,yva]))

    ptr=model.predict(Xtr); pva=model.predict(Xva); pte=model.predict(Xte)
    mtr=(float(nse(ytr,ptr)), float(kge(ytr,ptr)))
    mva=(float(nse(yva,pva)), float(kge(yva,pva)))
    mte=(float(nse(yte,pte)), float(kge(yte,pte)))

    plt.figure(figsize=(12,6))
    plt.plot(tte,yte,label='Observed t+7',lw=1.2)
    plt.plot(tte,pte,label='Predicted t+7 (Deep MLP)',lw=1.2)
    txt=(f"Train NSE/KGE: {mtr[0]:.3f}/{mtr[1]:.3f}\n"
         f"Val NSE/KGE:   {mva[0]:.3f}/{mva[1]:.3f}\n"
         f"Test NSE/KGE:  {mte[0]:.3f}/{mte[1]:.3f}\n"
         f"Direct 7-day forecast. Test unseen.")
    plt.gca().text(0.02,0.98,txt,transform=plt.gca().transAxes,va='top',bbox=dict(fc='white',alpha=.88))
    plt.title('BTC-EUR Deep Direct Forecast (7 days ahead)')
    plt.xlabel('Date'); plt.ylabel('EUR'); plt.legend(); plt.tight_layout()
    out='btc_deep_forecast_7d.png'; plt.savefig(out,dpi=170)

    print('TRAIN',mtr)
    print('VAL',mva)
    print('TEST',mte)
    print('PLOT',out)

if __name__=='__main__':
    main()

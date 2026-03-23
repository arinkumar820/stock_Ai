import pandas as pd
import numpy as np
import os
import argparse
import pmdarima as pm
from sklearn.metrics import accuracy_score
import pickle

def train_arima(ticker):
    print(f"--- Training ARIMA for {ticker} ---")
    # Load raw closing prices because ARIMA needs non-stationary original series (or log prices)
    df = pd.read_csv(f"data/processed/{ticker}_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)
    
    # Needs to match train/val split
    from src.utils import load_config
    config = load_config()
    train_end = pd.to_datetime(config['data_split']['train_end'])
    val_end = pd.to_datetime(config['data_split']['val_end'])
    
    # Use 'close' for ARIMA
    train = df[df.index <= train_end]['close'].dropna()
    val = df[(df.index > train_end) & (df.index <= val_end)]['close'].dropna()
    
    # It takes very long to auto_arima on large data. Use last 250 days for fitting.
    train_short = train.iloc[-250:]
    
    print(f"Fitting Auto-ARIMA on {len(train_short)} points...")
    model = pm.auto_arima(
        train_short,
        start_p=0, start_q=0,
        max_p=3, max_q=3, d=None, max_d=1,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        n_jobs=-1
    )
    print(f"Best ARIMA model for {ticker}: {model.order}")
    
    # Save Model
    os.makedirs('models/arima', exist_ok=True)
    with open(f"models/arima/{ticker}_model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    # Evaluate on Validation set
    # ARIMA predicts the actual close price. We convert to direction by comparing to previous day close.
    # Since we are doing validation, we do a 1-step ahead forecast rolling or just a dynamic forecast?
    # A true 1-step walk-forward is needed for fair directional accuracy.
    print("Evaluating on Validation (walk-forward 1-step)...")
    val_preds = []
    
    # Walk-forward 1-step ahead predicting
    history = list(train_short.values)
    val_actuals = []
    prev_closes = []
    
    for i in range(len(val)):
        # Fit a quick update
        if i > 0:
            model.update(val.iloc[i-1])
        
        # Predict next step
        preds = model.predict(n_periods=1)
        fc = preds.iloc[0] if isinstance(preds, pd.Series) else preds[0]
        val_preds.append(fc)
        
        # We need yesterday's close to determine direction
        if i == 0:
            prev_closes.append(train.iloc[-1])
        else:
            prev_closes.append(val.iloc[i-1])
            
        val_actuals.append(val.iloc[i])

    # Convert to direction
    # Pred dir = 1 if predicted_close > yesterday_close
    pred_dir = (np.array(val_preds) > np.array(prev_closes)).astype(int)
    actual_dir = (np.array(val_actuals) > np.array(prev_closes)).astype(int)
    
    acc = accuracy_score(actual_dir, pred_dir)
    print(f"ARIMA Validation Accuracy for {ticker}: {acc*100:.2f}%")
    return acc

if __name__ == "__main__":
    from src.utils import load_config
    config = load_config()
    tickers = config['project']['tickers']
    accs = []
    for ticker in tickers:
        acc = train_arima(ticker)
        accs.append(acc)
    
    mean_acc = np.mean(accs)
    print(f"\nMean ARIMA Validation Accuracy: {mean_acc*100:.2f}%")

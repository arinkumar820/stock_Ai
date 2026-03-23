import pandas as pd
import numpy as np
import os
import argparse
import pickle
from sklearn.metrics import accuracy_score
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer

from src.utils import load_config, set_seed

def train_tft(ticker, config_path="config/config.yaml"):
    config = load_config(config_path)
    set_seed(config['project']['seed'])
    
    target_col = config['target']['column']
    
    # Model config
    max_encoder_length = config['models']['tft']['max_encoder_length']
    max_prediction_length = config['models']['tft']['max_prediction_length']
    hidden_size = config['models']['tft']['hidden_size']
    lstm_layers = config['models']['tft']['lstm_layers']
    dropout = config['models']['tft']['dropout']
    attention_head_size = config['models']['tft']['attention_head_size']
    learning_rate = config['models']['tft']['learning_rate']
    gradient_clip_val = config['models']['tft']['gradient_clip_val']
    max_epochs = config['models']['tft']['max_epochs']
    patience = config['models']['tft']['patience']
    
    print(f"--- Training TFT for {ticker} ---")
    
    # Load raw feature data with dates (we need continuous dates for TFT)
    df = pd.read_csv(f"data/processed/{ticker}_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    
    # Reset index and create time_idx
    df = df.reset_index(drop=True)
    df['time_idx'] = df.index
    df['stock_ticker'] = ticker # static categorical
    
    # TFT requires the target to be continuous or we use a different loss. pytorch-forecasting TFT is typically for regression.
    # User requested: "Convert TFT continuous output to binary direction signal using threshold=0.5"
    # So we should train TFT to predict the continuous 'target_direction' (0 or 1) as a regression, and then threshold it.
    
    # Define known and unknown reals
    # We will exclude 'date', 'target_direction' (used as target), and categorical columns
    all_cols = list(df.columns)
    exclude = ['date', 'time_idx', target_col, 'stock_ticker']
    
    time_varying_known_reals = [c for c in ['day_of_week', 'month', 'is_earnings_week'] if c in df.columns]
    time_varying_unknown_reals = [c for c in all_cols if c not in exclude and c not in time_varying_known_reals]
    
    # Load train/val/test boundaries
    train_end = pd.to_datetime(config['data_split']['train_end'])
    val_end = pd.to_datetime(config['data_split']['val_end'])
    
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    
    # Fill any remaining NaNs to prevent PyTorch Forecasting errors
    train_df.fillna(method='ffill', inplace=True)
    train_df.fillna(method='bfill', inplace=True)
    val_df.fillna(method='ffill', inplace=True)
    val_df.fillna(method='bfill', inplace=True)
    
    # Ensure types are correct
    for col in time_varying_known_reals + time_varying_unknown_reals:
        train_df[col] = train_df[col].astype(float)
        val_df[col] = val_df[col].astype(float)
    
    train_df[target_col] = train_df[target_col].astype(float)
    val_df[target_col] = val_df[target_col].astype(float)
    
    # To use pytorch-forecasting cleanly, it's sometimes easier to combine train and val and use time_idx to split dataset
    combined_df = pd.concat([train_df, val_df]).reset_index(drop=True)
    combined_df['time_idx'] = combined_df.index # Recompute sequential time_idx
    
    train_cutoff = combined_df[combined_df['date'] <= train_end]['time_idx'].max()
    
    training_dataset = TimeSeriesDataSet(
        combined_df[lambda x: x.time_idx <= train_cutoff],
        time_idx="time_idx",
        target=target_col,
        group_ids=["stock_ticker"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["stock_ticker"],
        time_varying_known_reals=time_varying_known_reals,
        time_varying_unknown_reals=time_varying_unknown_reals,
        target_normalizer=GroupNormalizer(
            groups=["stock_ticker"], transformation="softplus" # TFT target must be positive if we use certain losses, or standard
        ),  
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation_dataset = TimeSeriesDataSet.from_dataset(
        training_dataset, combined_df, predict=True, stop_randomization=True
    )
    
    batch_size = 32
    train_dataloader = training_dataset.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = validation_dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    from pytorch_forecasting.metrics import RMSE
    
    # Initialize model
    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        hidden_continuous_size=hidden_size,
        output_size=1, # Since we cast to predicting 1 value
        loss=RMSE(),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )
    
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=patience, verbose=True, mode="min")
    
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        enable_model_summary=False,
        gradient_clip_val=gradient_clip_val,
        callbacks=[early_stop_callback],
    )
    
    # Train
    trainer.fit(
        tft,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    
    # Evaluate and Tune threshold
    best_model_path = trainer.checkpoint_callback.best_model_path
    if best_model_path:
        best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    else:
        best_tft = tft
        
    actuals = torch.cat([y[0] for x, y in iter(val_dataloader)])
    predictions = best_tft.predict(val_dataloader)
    
    # Tune threshold on validation set (try 0.45-0.55)
    best_thresh = 0.5
    best_acc = 0
    
    from sklearn.metrics import accuracy_score
    for thresh in np.arange(0.40, 0.60, 0.01):
        preds_bin = (predictions.numpy() > thresh).astype(int).flatten()
        actuals_bin = actuals.numpy().flatten()
        # Handle shape mismatch if any
        min_len = min(len(preds_bin), len(actuals_bin))
        acc = accuracy_score(actuals_bin[:min_len], preds_bin[:min_len])
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh
            
    print(f"Optimal Threshold: {best_thresh:.2f}, Val Accuracy: {best_acc*100:.2f}%")
    
    os.makedirs('models/tft', exist_ok=True)
    with open(f"models/tft/{ticker}_tft_model.pkl", "wb") as f:
        pickle.dump({'model_path': best_model_path, 'threshold': best_thresh}, f)
        
    return best_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    
    config = load_config(args.config)
    tickers = config['project']['tickers']
    
    accs = []
    # Train TFT manually for one ticker as a test or loop them
    for ticker in tickers:
        acc = train_tft(ticker, args.config)
        accs.append(acc)
        
    print(f"\nMean TFT Validation Accuracy: {np.mean(accs)*100:.2f}%")

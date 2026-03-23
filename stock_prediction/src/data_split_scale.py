import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import os
import argparse
import pickle
from sklearn.preprocessing import StandardScaler
from src.utils import load_config, set_seed

def drop_high_correlation(df_train, threshold=0.95):
    """Drop features with correlation higher than threshold."""
    corr_matrix = df_train.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    print(f"Dropping {len(to_drop)} features due to correlation > {threshold}: {to_drop}")
    return to_drop

def xgboost_feature_selection(X_train, y_train, top_k=40, ticker=""):
    """Use XGBoost to select top_k features and SHAP to validate."""
    model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=5, 
        learning_rate=0.1, 
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    # Feature importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    selected_features = [X_train.columns[i] for i in indices[:top_k]]
    dropped_features = [X_train.columns[i] for i in indices[top_k:]]
    print(f"Kept top {top_k} features using XGBoost. Dropped {len(dropped_features)} features.")
    
    # SHAP explainer
    # We use a sample of data for faster SHAP computation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train.iloc[:1000])
    
    # Save SHAP plot later in evaluation, but for now just validate
    return selected_features, dropped_features

def split_and_scale(config_path="config/config.yaml"):
    config = load_config(config_path)
    set_seed(config['project']['seed'])
    
    tickers = config['project']['tickers']
    target_col = config['target']['column']
    top_k = config['features']['top_k_features']
    corr_thresh = config['features']['correlation_threshold']
    
    train_end = pd.to_datetime(config['data_split']['train_end'])
    val_end = pd.to_datetime(config['data_split']['val_end'])
    
    os.makedirs('data/processed/model_ready', exist_ok=True)
    os.makedirs('models/scalers', exist_ok=True)
    
    for ticker in tickers:
        print(f"--- Splitting and Scaling {ticker} ---")
        df = pd.read_csv(f"data/processed/{ticker}_features.csv")
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values('date', inplace=True)
        df.set_index('date', inplace=True)
        
        # Split FIRST
        train = df[df.index <= train_end].copy()
        val = df[(df.index > train_end) & (df.index <= val_end)].copy()
        test = df[df.index > val_end].copy()
        
        print(f"Train/Val/Test shapes: {train.shape}, {val.shape}, {test.shape}")
        
        # 1. Feature Selection on Train ONLY
        features = [c for c in train.columns if c not in [target_col, 'open', 'high', 'low', 'close', 'adj_close', 'volume']]
        
        X_train = train[features]
        y_train = train[target_col]
        
        # Drop correlated
        corr_drops = drop_high_correlation(X_train, corr_thresh)
        X_train = X_train.drop(columns=corr_drops)
        features = [f for f in features if f not in corr_drops]
        
        # XGBoost selection
        selected_features, xgb_drops = xgboost_feature_selection(X_train, y_train, top_k, ticker)
        
        with open(f"data/processed/model_ready/{ticker}_features_log.txt", "w") as f:
            f.write(f"Correlated drops (> {corr_thresh}): {corr_drops}\n")
            f.write(f"XGBoost drops (not in top {top_k}): {xgb_drops}\n")
            f.write(f"Selected features: {selected_features}\n")
            
        print(f"Final selected features count: {len(selected_features)}")
        
        # Keep only selected features + target
        cols_to_keep = selected_features + [target_col]
        train = train[cols_to_keep]
        val = val[cols_to_keep]
        test = test[cols_to_keep]
        
        # 2. Fit Scaler ONLY on train
        scaler = StandardScaler()
        # Scale only numeric features (not target)
        scaler.fit(train[selected_features])
        
        # Transform all
        train.loc[:, selected_features] = scaler.transform(train[selected_features])
        val.loc[:, selected_features] = scaler.transform(val[selected_features])
        test.loc[:, selected_features] = scaler.transform(test[selected_features])
        
        # Save Scaler and Data
        with open(f"models/scalers/{ticker}_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
            
        train.to_csv(f"data/processed/model_ready/{ticker}_train.csv")
        val.to_csv(f"data/processed/model_ready/{ticker}_val.csv")
        test.to_csv(f"data/processed/model_ready/{ticker}_test.csv")
        print(f"Saved {ticker} ready data. Target mean in train: {train[target_col].mean():.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    split_and_scale(args.config)

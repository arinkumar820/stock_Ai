import pandas as pd
import numpy as np
import os
import argparse
import xgboost as xgb
import optuna
import pickle
from sklearn.metrics import accuracy_score
from src.utils import load_config, set_seed

def train_xgboost(ticker, config_path="config/config.yaml"):
    config = load_config(config_path)
    set_seed(config['project']['seed'])
    
    target_col = config['target']['column']
    n_trials = config['models']['xgboost']['n_trials']
    early_stopping = config['models']['xgboost']['early_stopping_rounds']
    
    print(f"--- Training XGBoost for {ticker} ---")
    train = pd.read_csv(f"data/processed/model_ready/{ticker}_train.csv")
    val = pd.read_csv(f"data/processed/model_ready/{ticker}_val.csv")
    
    X_train = train.drop(columns=['date', target_col])
    y_train = train[target_col]
    X_val = val.drop(columns=['date', target_col])
    y_val = val[target_col]
    
    def objective(trial):
        params = {
            'objective': 'binary:logistic',
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
            'random_state': 42,
            'eval_metric': 'logloss',
            'tree_method': 'hist',
            'early_stopping_rounds': early_stopping
        }
        
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        return acc # Optuna will maximize this

    # Reduce verbosity of optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    print(f"Running Optuna tuning for {n_trials} trials...")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_params['objective'] = 'binary:logistic'
    best_params['random_state'] = 42
    best_params['eval_metric'] = 'logloss'
    best_params['tree_method'] = 'hist'
    best_params['early_stopping_rounds'] = early_stopping
    
    print(f"Best XGBoost Params for {ticker}: {best_params}")
    
    # Train best model
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    val_preds = best_model.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"XGBoost Validation Accuracy for {ticker}: {val_acc*100:.2f}%\n")
    
    os.makedirs('models/xgboost', exist_ok=True)
    with open(f"models/xgboost/{ticker}_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
        
    return val_acc, best_params

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    
    config = load_config(args.config)
    tickers = config['project']['tickers']
    
    accs = []
    for ticker in tickers:
        acc, _ = train_xgboost(ticker, args.config)
        accs.append(acc)
        
    print(f"\nMean XGBoost Validation Accuracy: {np.mean(accs)*100:.2f}%")

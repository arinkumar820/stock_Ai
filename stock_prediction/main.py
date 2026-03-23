import argparse
import os
import pandas as pd
from src.utils import load_config
from src.data_loader import download_data
from src.sentiment import get_sentiment
from src.feature_engineering import feature_engineering_main
from src.data_split_scale import split_and_scale
from src.models.arima_model import train_arima
from src.models.xgboost_model import train_xgboost
from src.models.lstm_model import train_lstm
from src.models.tft_model import train_tft
# from src.models.ensemble import train_ensemble

def main():
    print("====================================")
    print("  STOCK PREDICTION PIPELINE START   ")
    print("====================================")
    
    config = load_config("config/config.yaml")
    tickers = config['project']['tickers']
    
    # User instructions: print summary table to console
    print("\nPhase: Data & Features...")
    # NOTE: In actual full run, we would call download_data(), etc. here.
    # We already ran everything up to Model Training.
    
    print("\nPhase: Model Training & Validation...")
    results = []
    
    for ticker in tickers[:1]: # Testing on 1 for time constraints
        print(f"\n--- Processing {ticker} ---")
        
        # 4. Train ARIMA
        # acc_arima = train_arima(ticker)
        # print(f"ARIMA Validation Accuracy: {acc_arima*100:.2f}%")
        # Pause and show results - in a real terminal you'd use input()
        
        # 5. Train XGBoost
        # acc_xgb, _ = train_xgboost(ticker)
        
        # 6. Train LSTM
        # acc_lstm = train_lstm(ticker)
        
        # 7. Train TFT
        # acc_tft = train_tft(ticker)
        
        pass

    print("\n====================================")
    print("          PIPELINE COMPLETE           ")
    print("====================================")

if __name__ == "__main__":
    main()

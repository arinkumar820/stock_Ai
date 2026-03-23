import yfinance as yf
import pandas as pd
import os
import argparse
from src.utils import load_config, set_seed

def download_data(config_path="config/config.yaml"):
    """
    Downloads raw OHLCV data for all tickers from yfinance and saves them to data/raw/
    """
    config = load_config(config_path)
    set_seed(config['project']['seed'])
    
    tickers = config['project']['tickers']
    # Add market symbols to download
    market_symbols = ['^VIX', '^GSPC', 'QQQ']
    all_symbols = tickers + market_symbols
    
    start_date = config['project']['start_date']
    end_date = config['project']['end_date']
    
    print(f"Downloading data for {all_symbols} from {start_date} to {end_date}")
    
    all_data = {}
    
    for ticker in all_symbols:
        print(f"Fetching {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date)
        
        # yfinance sometimes returns multi-index columns, flatten them if so
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
            
        # Reset index to make Date a column
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns] # 'date', 'open', 'high', 'low', 'close', 'adj close', 'volume'
        
        # Rename 'adj close' to 'adj_close'
        if 'adj close' in df.columns:
            df.rename(columns={'adj close': 'adj_close'}, inplace=True)
            
        print(f"{ticker} shape: {df.shape}")
        print(f"{ticker} nulls:\n{df.isnull().sum()}")
        print("-" * 30)
        
        # Save to raw
        output_path = f"data/raw/{ticker}.csv"
        df.to_csv(output_path, index=False)
        all_data[ticker] = df
        
    print("Data download complete.")
    return all_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    
    download_data(args.config)

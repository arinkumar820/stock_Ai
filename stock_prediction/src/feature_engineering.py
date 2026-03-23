import pandas as pd
import numpy as np
import ta
import os
import argparse
from src.utils import load_config, set_seed

def compute_indicators(df):
    """
    Computes all technical indicators ensuring no lookahead bias using 'ta' library.
    Assuming data is sorted by date ascending.
    """
    df = df.copy()
    
    # Target Variable: 1 if tomorrow's close > today's close, else 0
    df['target_direction'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    # PRICE FEATURES
    for d in [1, 3, 5, 10, 21]:
        df[f'log_return_{d}d'] = np.log(df['close'] / df['close'].shift(d))
        
    for lag in range(1, 11):
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        
    for window in [5, 10, 21]:
        df[f'rolling_mean_{window}'] = df['close'].transform(lambda x: x.rolling(window).mean())
        df[f'rolling_std_{window}'] = df['close'].transform(lambda x: x.rolling(window).std())
        df[f'rolling_min_{window}'] = df['close'].transform(lambda x: x.rolling(window).min())
        df[f'rolling_max_{window}'] = df['close'].transform(lambda x: x.rolling(window).max())

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # MOMENTUM
    for length in [9, 14, 21]: 
        df[f'rsi_{length}'] = ta.momentum.RSIIndicator(df['close'], window=length).rsi()
    macd = ta.trend.MACD(df['close'], window_fast=12, window_slow=26, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'], window=14, smooth_window=3)
    df['stoch_k'] = stoch.stoch()
    df['stoch_d'] = stoch.stoch_signal()
    
    for length in [5, 10, 21]: 
        df[f'roc_{length}'] = ta.momentum.ROCIndicator(df['close'], window=length).roc()
        
    df['willr_14'] = ta.momentum.WilliamsRIndicator(df['high'], df['low'], df['close'], lbp=14).williams_r()
    
    # TREND
    for length in [9, 21, 50, 200]: 
        df[f'ema_{length}'] = ta.trend.EMAIndicator(df['close'], window=length).ema_indicator()
    for length in [20, 50, 200]: 
        df[f'sma_{length}'] = ta.trend.SMAIndicator(df['close'], window=length).sma_indicator()
        
    adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
    df['adx'] = adx.adx()
    df['adx_pos'] = adx.adx_pos()
    df['adx_neg'] = adx.adx_neg()
    
    df['psar'] = ta.trend.PSARIndicator(df['high'], df['low'], df['close']).psar()
    
    ichimoku = ta.trend.IchimokuIndicator(df['high'], df['low'])
    df['ichimoku_a'] = ichimoku.ichimoku_a()
    df['ichimoku_b'] = ichimoku.ichimoku_b()
    df['ichimoku_base_line'] = ichimoku.ichimoku_base_line()
    df['ichimoku_conversion_line'] = ichimoku.ichimoku_conversion_line()
        
    # VOLATILITY
    bbands = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_high'] = bbands.bollinger_hband()
    df['bb_low'] = bbands.bollinger_lband()
    df['bb_mid'] = bbands.bollinger_mavg()
    df['bb_pband'] = bbands.bollinger_pband()
    df['bb_wband'] = bbands.bollinger_wband()
    
    atr = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
    df['atr_14_norm'] = atr / df['close']
    
    if 'log_return_1d' in df.columns:
        df['hist_vol_21'] = df['log_return_1d'].rolling(21).std() * np.sqrt(252)
        df['hist_vol_63'] = df['log_return_1d'].rolling(63).std() * np.sqrt(252)
        
    kc = ta.volatility.KeltnerChannel(df['high'], df['low'], df['close'], window=20, window_atr=20)
    df['kc_high'] = kc.keltner_channel_hband()
    df['kc_low'] = kc.keltner_channel_lband()
    df['kc_mid'] = kc.keltner_channel_mband()

    # VOLUME
    df['obv'] = ta.volume.OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
    df['volume_sma_20'] = df['volume'].rolling(20).mean()
    df['volume_ratio_20d'] = df['volume'] / df['volume_sma_20']
    df['cmf_20'] = ta.volume.ChaikinMoneyFlowIndicator(df['high'], df['low'], df['close'], df['volume'], window=20).chaikin_money_flow()
    df['vwap'] = ta.volume.VolumeWeightedAveragePrice(df['high'], df['low'], df['close'], df['volume']).volume_weighted_average_price()

    # CALENDAR
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_earnings_week'] = (df['date'].dt.isocalendar().week % 13 == 0).astype(int)

    return df

def feature_engineering_main(config_path="config/config.yaml"):
    config = load_config(config_path)
    tickers = config['project']['tickers']
    os.makedirs('data/processed', exist_ok=True)
    
    market_dfs = {}
    for sy, col_name in zip(['^VIX', '^GSPC', 'QQQ'], ['vix', 'sp500_ret', 'qqq_ret']):
        p = f"data/raw/{sy}.csv"
        if os.path.exists(p):
            mdf = pd.read_csv(p)
            mdf['date'] = pd.to_datetime(mdf['date'])
            if sy != '^VIX':
                mdf[col_name] = mdf['close'].pct_change()
            else:
                mdf[col_name] = mdf['close']
            market_dfs[sy] = mdf[['date', col_name]].dropna()

    for ticker in tickers:
        print(f"Processing features for {ticker}...")
        raw_path = f"data/raw/{ticker}.csv"
        if not os.path.exists(raw_path):
            continue
            
        df = pd.read_csv(raw_path)
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values('date', inplace=True)
        
        df = compute_indicators(df)
        
        for sy, col_name in zip(['^VIX', '^GSPC', 'QQQ'], ['vix', 'sp500_ret', 'qqq_ret']):
            if sy in market_dfs:
                df = pd.merge(df, market_dfs[sy], on='date', how='left')
                df[col_name] = df[col_name].ffill()

        sent_path = f"data/sentiment/{ticker}_sentiment.csv"
        if os.path.exists(sent_path):
            sdf = pd.read_csv(sent_path)
            sdf['date'] = pd.to_datetime(sdf['date'])
            df = pd.merge(df, sdf, on='date', how='left')
            df.fillna(method='ffill', inplace=True)
        else:
            df['sentiment_pos'] = 0.33
            df['sentiment_neg'] = 0.33
            df['sentiment_neu'] = 0.34
            df['sentiment_ma_3'] = 0.0
            df['sentiment_ma_7'] = 0.0
            df['sentiment_momentum'] = 0.0
        
        df.dropna(subset=['target_direction'], inplace=True)
        df.dropna(inplace=True)
        
        processed_path = f"data/processed/{ticker}_features.csv"
        df.to_csv(processed_path, index=False)
        print(f"{ticker} generated shape: {df.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    feature_engineering_main(args.config)

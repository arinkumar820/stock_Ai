import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, matthews_corrcoef
from sklearn.utils import resample
import warnings
warnings.filterwarnings("ignore")

def calc_financial_metrics(actual_returns, signals):
    """
    actual_returns: daily pct_change of asset
    signals: 1 for long, 0 for out (or -1 for short depending on strategy). Here user says predict direction, so assume 1 is Long, 0 is Cash.
    """
    strategy_returns = actual_returns * signals.shift(1).fillna(0) # shift signals by 1 to prevent leakage
    
    # Cumulative return
    cum_returns = (1 + strategy_returns).cumprod()
    bh_returns = (1 + actual_returns).cumprod()
    
    total_return = (cum_returns.iloc[-1] - 1) * 100
    bh_total_return = (bh_returns.iloc[-1] - 1) * 100
    
    # Sharpe Ratio (annualized)
    mean_ret = strategy_returns.mean()
    std_ret = strategy_returns.std()
    sharpe = (mean_ret / std_ret) * np.sqrt(252) if std_ret > 0 else 0
    
    # Max Drawdown
    rolling_max = cum_returns.cummax()
    drawdowns = (cum_returns - rolling_max) / rolling_max
    mdd = drawdowns.min() * 100
    
    # Win rate
    winning_days = len(strategy_returns[strategy_returns > 0])
    total_trade_days = len(strategy_returns[strategy_returns != 0])
    win_rate = (winning_days / total_trade_days * 100) if total_trade_days > 0 else 0
    
    # Profit factor
    gross_profits = strategy_returns[strategy_returns > 0].sum()
    gross_losses = abs(strategy_returns[strategy_returns < 0].sum())
    profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else float('inf')
    
    return {
        'total_return_%': total_return,
        'benchmark_return_%': bh_total_return,
        'sharpe': sharpe,
        'max_drawdown_%': mdd,
        'win_rate_%': win_rate,
        'profit_factor': profit_factor
    }

def bootstrap_accuracy(y_true, y_pred, n_iters=1000):
    np.random.seed(42)
    accs = []
    n = len(y_true)
    for _ in range(n_iters):
        indices = np.random.randint(0, n, n)
        acc = accuracy_score(y_true[indices], y_pred[indices])
        accs.append(acc)
    return np.percentile(accs, 2.5), np.percentile(accs, 97.5)

def evaluate_predictions(y_true, y_pred, y_prob=None, returns=None, ticker="", model_name=""):
    os.makedirs(f'results/metrics', exist_ok=True)
    os.makedirs(f'results/plots', exist_ok=True)
    
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    mcc = matthews_corrcoef(y_true, y_pred)
    
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    ci_lower, ci_upper = bootstrap_accuracy(y_true, y_pred)
    
    print(f"[{model_name} - {ticker}] Acc: {acc*100:.2f}% (CI: {ci_lower*100:.1f}-{ci_upper*100:.1f}%) | MCC: {mcc:.3f} | AUC: {auc:.3f}")
    
    metrics = {
        'Model': model_name,
        'Ticker': ticker,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'MCC': mcc,
        'AUC': auc,
        'CI_Lower': ci_lower,
        'CI_Upper': ci_upper
    }
    
    if returns is not None:
        fin_mets = calc_financial_metrics(returns, pd.Series(y_pred))
        metrics.update(fin_mets)
        
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{ticker} - {model_name} Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'results/plots/cm_{model_name}_{ticker}.png', bbox_inches='tight')
    plt.close()
    
    return metrics

import pandas as pd
import numpy as np
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
import copy
from src.utils import load_config, set_seed

class LSTMBaseline(nn.Module):
    def __init__(self, input_dim):
        super(LSTMBaseline, self).__init__()
        self.batch_norm1 = nn.BatchNorm1d(input_dim)
        
        # PyTorch LSTMs take input of shape (seq_len, batch, input_dim) or (batch, seq_len, input_dim) if batch_first=True
        self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        
        self.lstm3 = nn.LSTM(64, 32, batch_first=True)
        self.drop3 = nn.Dropout(0.2)
        
        self.seq_model = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x is (batch, seq, features)
        # Apply batch_norm to features -> need to reshape
        batch, seq, feats = x.shape
        x = x.view(-1, feats)
        x = self.batch_norm1(x)
        x = x.view(batch, seq, feats)
        
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        
        out, _ = self.lstm2(out)
        out = self.drop2(out)
        
        out, _ = self.lstm3(out)
        # Take the last sequence output
        out = self.drop3(out[:, -1, :])
        
        return self.seq_model(out)

def create_sequences(X, y, seq_length=60):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X.iloc[i:(i + seq_length)].values)
        ys.append(y.iloc[i + seq_length])
    return np.array(Xs), np.array(ys)

def train_lstm(ticker, config_path="config/config.yaml"):
    config = load_config(config_path)
    set_seed(config['project']['seed'])
    
    target_col = config['target']['column']
    seq_length = config['models']['lstm']['sequence_length']
    batch_size = config['models']['lstm']['batch_size']
    epochs = config['models']['lstm']['epochs']
    lr = config['models']['lstm']['learning_rate']
    patience = config['models']['lstm']['patience']
    
    print(f"--- Training LSTM for {ticker} ---")
    train = pd.read_csv(f"data/processed/model_ready/{ticker}_train.csv")
    val = pd.read_csv(f"data/processed/model_ready/{ticker}_val.csv")
    
    X_train_df = train.drop(columns=['date', target_col])
    y_train_df = train[target_col]
    X_val_df = val.drop(columns=['date', target_col])
    y_val_df = val[target_col]
    
    X_train_seq, y_train_seq = create_sequences(X_train_df, y_train_df, seq_length)
    X_val_seq, y_val_seq = create_sequences(X_val_df, y_val_df, seq_length)
    
    # Convert to Tensors
    train_data = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), 
                               torch.tensor(y_train_seq, dtype=torch.float32).unsqueeze(1))
    val_data = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), 
                             torch.tensor(y_val_seq, dtype=torch.float32).unsqueeze(1))
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMBaseline(input_dim=X_train_seq.shape[2]).to(device)
    
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=7)
    
    best_val_loss = float('inf')
    best_model_weights = None
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_b.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0
        all_preds = []
        all_y = []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds = model(X_b)
                loss = criterion(preds, y_b)
                val_loss += loss.item() * X_b.size(0)
                all_preds.extend((preds > 0.5).int().cpu().numpy())
                all_y.extend(y_b.int().cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(all_y, all_preds)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
            
    print(f"LSTM Training Complete. Best Val Loss: {best_val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
    
    model.load_state_dict(best_model_weights)
    os.makedirs('models/lstm', exist_ok=True)
    torch.save(model.state_dict(), f"models/lstm/{ticker}_model.pth")
    
    return val_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    
    config = load_config(args.config)
    tickers = config['project']['tickers']
    
    accs = []
    for ticker in tickers:
        acc = train_lstm(ticker, args.config)
        accs.append(acc)
        
    print(f"\nMean LSTM Validation Accuracy: {np.mean(accs)*100:.2f}%")

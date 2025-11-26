import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time

# Add Crossformer to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../'))
crossformer_root = os.path.join(project_root, 'Research_and_Training', '03_Models', 'Crossformer-master')
sys.path.append(crossformer_root)

from cross_models.cross_former import Crossformer
from datasets.dataset_ais import AISDataset
import config_params as config

# Configuration
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_ROOT = os.path.join(project_root, 'Research_and_Training', '02_Data', 'processed_ais')
SAVE_DIR = os.path.join(project_root, 'Research_and_Training', '03_Models', 'checkpoints')

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def gaussian_nll_loss(mu, log_var, target):
    """
    Negative Log Likelihood for Gaussian Distribution.
    log_var = log(sigma^2)
    Loss = 0.5 * (log_var + (target - mu)^2 / exp(log_var))
    """
    var = torch.exp(log_var)
    loss = 0.5 * (log_var + (target - mu)**2 / var)
    return loss.mean()

def train():
    print(f"Training on device: {DEVICE}")
    
    # 1. Load Data
    train_dataset = AISDataset(root_path=DATA_ROOT, flag='train', data_path='Anchorage_Target')
    val_dataset = AISDataset(root_path=DATA_ROOT, flag='val', data_path='Anchorage_Target')
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # 2. Initialize Model
    # Params from config or defaults
    model = Crossformer(
        data_dim=7,         # Lat, Lon, SOG, COG, Head, Dist, HeadChange
        in_len=config.INPUT_SEQ_LEN, # From config (e.g., 120)
        out_len=1,          # Not used for regression but required by init
        seg_len=6,          # Segment length
        win_size=2,
        factor=10,
        d_model=256,
        d_ff=512,
        n_heads=4,
        e_layers=3,
        dropout=0.1,
        device=DEVICE,
        task_name='probabilistic_regression'
    ).to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_loss = float('inf')
    
    # 3. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = []
        
        for i, (batch_x, batch_y, _, _) in enumerate(train_loader):
            optimizer.zero_grad()
            
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE) # [B, 1]
            
            # Forward
            mu, log_sigma = model(batch_x)
            
            # Loss
            loss = gaussian_nll_loss(mu, log_sigma, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss.append(loss.item())
            
            if (i+1) % 10 == 0:
                print(f"Epoch {epoch+1} | Batch {i+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
        avg_train_loss = np.mean(train_loss)
        
        # Validation
        model.eval()
        val_loss = []
        with torch.no_grad():
            for batch_x, batch_y, _, _ in val_loader:
                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)
                
                mu, log_sigma = model(batch_x)
                loss = gaussian_nll_loss(mu, log_sigma, batch_y)
                val_loss.append(loss.item())
                
        avg_val_loss = np.mean(val_loss)
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Save Best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best_crossformer.pth'))
            print("Saved best model.")

if __name__ == '__main__':
    train()

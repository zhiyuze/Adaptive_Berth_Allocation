# dataset_ais.py
# Custom Dataset for AIS Trajectory Data (Probabilistic Regression)

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import glob

class AISDataset(Dataset):
    def __init__(self, root_path, flag='train', size=None, features='M', data_path='Anchorage_Target', 
                 target='OT', scale=True, timeenc=0, freq='h'):
        """
        Args:
            root_path: Path to the processed_ais directory.
            flag: 'train', 'val', or 'test'.
            size: [seq_len, label_len, pred_len] (Not strictly used for regression but kept for compatibility)
            features: 'M' for multivariate.
            data_path: Subfolder name containing the split data (e.g. 'Anchorage_Target').
        """
        self.flag = flag
        self.root_path = root_path
        self.data_path = data_path
        
        # Load all CSV files in the specific split folder
        self.split_path = os.path.join(self.root_path, self.data_path, self.flag)
        self.files = glob.glob(os.path.join(self.split_path, "*.csv"))
        
        if len(self.files) == 0:
            print(f"Warning: No files found in {self.split_path}")
            
        self.cache = {} # Optional: Cache loaded data if memory allows

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]
        
        # Load CSV
        # Filename format: MMSI_VoyageID_Label.csv
        # We need to parse the label from the filename or read it if it's in the file?
        # In 1.2_trajectory_extraction.py, we saved X as CSV. 
        # The label Y is in the filename: "{mmsi}_{v_id}_{Y:.2f}.csv"
        
        filename = os.path.basename(file_path)
        try:
            # Parse label from filename
            # Example: 123456789_1_45.50.csv
            # We need to be careful about the split.
            parts = filename.replace('.csv', '').split('_')
            label_val = float(parts[-1])
        except:
            print(f"Error parsing label from {filename}")
            label_val = 0.0
            
        df = pd.read_csv(file_path)
        
        # Features: lat, lon, sog, cog, heading, dist_to_anchorage, heading_change
        # We need to ensure the order matches config.
        # Let's assume the CSV has headers and we select specific columns.
        # For Crossformer, we usually need a fixed number of dimensions.
        # Let's use: ['lat', 'lon', 'sog', 'cog', 'heading', 'dist_to_anchorage', 'heading_change']
        cols = ['lat', 'lon', 'sog', 'cog', 'heading', 'dist_to_anchorage', 'heading_change']
        
        # Handle missing columns if any
        for c in cols:
            if c not in df.columns:
                df[c] = 0.0
                
        data_x = df[cols].values
        
        # Normalize? 
        # Ideally we should compute global mean/std for normalization.
        # For now, let's assume raw values or simple local normalization if needed.
        # Crossformer usually expects normalized inputs. 
        # TODO: Implement global scaler. For now, return raw.
        
        # Convert to tensor
        seq_x = torch.tensor(data_x, dtype=torch.float32)
        
        # Label: We need to predict the distribution of arrival time.
        # The ground truth is the scalar arrival time (delta_t).
        # We return it as a tensor.
        seq_y = torch.tensor([label_val], dtype=torch.float32)
        
        # Crossformer expects: batch_x, batch_y, batch_x_mark, batch_y_mark
        # We don't have time marks implemented yet, return zeros.
        seq_x_mark = torch.zeros((seq_x.shape[0], 4), dtype=torch.float32) # Placeholder
        seq_y_mark = torch.zeros((1, 4), dtype=torch.float32) # Placeholder
        
        return seq_x, seq_y, seq_x_mark, seq_y_mark

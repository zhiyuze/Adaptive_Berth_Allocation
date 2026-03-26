import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class HABASDataset(Dataset):
    def __init__(self, root_path, flag='train', size=None, data_path='downstream', 
                 scale=True, scale_statistic=None):
        # size: [seq_len, label_len, pred_len] -> We only care about in_len (90)
        # flag: train/val/test
        self.flag = flag
        self.root_path = root_path
        self.prefix = data_path # e.g. 'downstream'
        
        # Load NPYs
        # Expecting: ./Model_Input/downstream_{flag}_X_enc.npy
        type_str = flag
        if type_str == 'val': type_str = 'val' # just to be sure
        
        self.X = np.load(os.path.join(root_path, f"{self.prefix}_{type_str}_X_enc.npy"))
        self.Y = np.load(os.path.join(root_path, f"{self.prefix}_{type_str}_Y.npy"))
        
        # Load X_mark
        self.X_mark = np.load(os.path.join(root_path, f"{self.prefix}_{type_str}_X_mark.npy")) 

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + 1 # wait, the npy is already windowed?
        # YES. Our npy shape is (N, 90, 8). Each index IS a sample.
        
        seq_x = self.X[index]
        seq_y = self.Y[index]
        seq_x_mark = self.X_mark[index]
        
        return seq_x, seq_x_mark, seq_y

    def __len__(self):
        return len(self.X)

    def inverse_transform(self, data):
        # We don't have the scaler inside the dataset instance easily unless we load it.
        # But for training/loss calculation (which happens in scaled space), we don't need this.
        # This is only used for visualization/evaluation if 'inverse=True' is passed.
        # We can implement it if needed, but for now let's return data as is.
        # Or load scaler if critical.
        return data

def get_dataloader(root_path, flag, size, batch_size, num_workers):
    data_set = HABASDataset(root_path=root_path, flag=flag, size=size)
    
    shuffle_flag = True if flag == 'train' else False
    drop_last = False
    
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=num_workers,
        drop_last=drop_last
    )
    return data_set, data_loader

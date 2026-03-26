from data.habas_loader import get_dataloader
from cross_exp.exp_basic import Exp_Basic
from cross_models.cross_former import Crossformer

from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torch.nn import DataParallel

import os
import time
import json
import pickle
import warnings

warnings.filterwarnings('ignore')

class JointGaussianLoss(nn.Module):
    """
    Dual-Objective Loss:
    Combines Gaussian NLL (for uncertainty) with L1 Loss (for aggressive absolute accuracy).
    This forces the model's mean prediction to tightly track the true value,
    instead of just passively learning a large variance to 'absorb' the error.
    """
    def __init__(self, alpha=0.5):
        super(JointGaussianLoss, self).__init__()
        self.alpha = alpha
        self.huber = nn.SmoothL1Loss()

    def _terms(self, mu, target, log_sigma):
        # Clamp log_sigma to prevent exploding gradients
        log_sigma = torch.clamp(log_sigma, min=-5.0, max=5.0)
        
        # 1. Uncertainty Loss (Gaussian NLL)
        var = torch.exp(log_sigma)
        nll_loss = torch.mean(0.5 * (log_sigma + (target - mu)**2 / var))
        
        # 2. Strict Tracking Loss (Huber) for robust point accuracy
        huber_loss = self.huber(mu, target)
        return nll_loss, huber_loss

    def forward(self, mu, target, log_sigma, nll_weight=1.0):
        nll_loss, huber_loss = self._terms(mu, target, log_sigma)
        
        return nll_weight * nll_loss + self.alpha * huber_loss

class Exp_crossformer(Exp_Basic):
    def __init__(self, args):
        super(Exp_crossformer, self).__init__(args)
    
    def _build_model(self):
        print(f"🛠️ Building Crossformer with data_dim={self.args.data_dim}, in_len={self.args.in_len}, out_len={self.args.out_len}")
        model = Crossformer(
            self.args.data_dim, 
            self.args.in_len, 
            self.args.out_len,
            self.args.seg_len,
            self.args.win_size,
            self.args.factor,
            self.args.d_model, 
            self.args.d_ff,
            self.args.n_heads, 
            self.args.e_layers,
            self.args.dropout, 
            self.args.baseline,
            self.device
        ).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        args = self.args
        data_set, data_loader = get_dataloader(
            args.root_path,
            flag=flag,
            size=[args.in_len, args.out_len],
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            # data_path=args.data_path # Remove this if get_dataloader signature doesn't match
        )
        return data_set, data_loader

    def _select_optimizer(self):
        sigma_params = []
        main_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if 'head_sigma' in name:
                sigma_params.append(p)
            else:
                main_params.append(p)

        model_optim = optim.Adam([
            {'params': main_params, 'lr': self.args.learning_rate},
            {'params': sigma_params, 'lr': self.args.learning_rate * 3.0},
        ])
        return model_optim
    
    def _select_criterion(self):
        criterion = JointGaussianLoss(alpha=0.5)
        return criterion

    def _sigma_spread_loss(self, log_sigma, min_std=0.18):
        # Prevent sigma collapse into near-constant values.
        sigma_std = torch.std(log_sigma, unbiased=False)
        return torch.relu(log_sigma.new_tensor(min_std) - sigma_std)

    def _sigma_calibration_loss(self, abs_err_detached, log_sigma):
        # Directly align predicted std with realized absolute error in batch.
        if abs_err_detached.numel() < 2:
            return log_sigma.new_tensor(0.0)
        pred_std = torch.sqrt(torch.exp(torch.clamp(log_sigma, min=-5.0, max=5.0)))
        target_std = torch.clamp(abs_err_detached, min=0.0, max=10.0)
        return nn.functional.smooth_l1_loss(pred_std, target_std)

    def _process_one_batch(self, _, batch_x, batch_y, batch_x_mark):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        
        # Keep single-step target shape as (B, 1, 1)
        if batch_y.dim() == 1:
            batch_y = batch_y.unsqueeze(-1)
        if batch_y.dim() == 2:
            batch_y = batch_y.unsqueeze(-1)

        pred_mu, pred_log_sigma = self.model(batch_x)

        # HABAS labels are single-step. If model outputs multi-step, use step-1 only.
        if pred_mu.size(1) > 1:
            pred_mu = pred_mu[:, :1, :]
            pred_log_sigma = pred_log_sigma[:, :1, :]

        return pred_mu, pred_log_sigma, batch_y

    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        total_loss = []
        with torch.no_grad():
            for i, (batch_x, batch_x_mark, batch_y) in enumerate(vali_loader):
                pred_mu, pred_log_sigma, true = self._process_one_batch(
                    vali_data, batch_x, batch_y, batch_x_mark)
                loss = criterion(pred_mu, true, pred_log_sigma) # Correct Order
                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag = 'train')
        vali_data, vali_loader = self._get_data(flag = 'val')
        test_data, test_loader = self._get_data(flag = 'test')

        path = os.path.join(self.args.checkpoints, setting)
        
        # --- FORCE CLEAN CHECKPOINTS ---
        import shutil
        if os.path.exists(path):
            print(f"🧹 Force cleaning checkpoint directory: {path}")
            shutil.rmtree(path)
        # -------------------------------

        if not os.path.exists(path):
            os.makedirs(path)
        with open(os.path.join(path, "args.json"), 'w') as f:
            json.dump(vars(self.args), f, indent=True)
            
        # Optional: Save Scaler stats if we had access (Dataset has no scaler now, so skip)
    
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        model_optim = self._select_optimizer()
        criterion =  self._select_criterion()

        print(f"🚀 Training Started. Epochs: {self.args.train_epochs}")

        for epoch in range(self.args.train_epochs):
            time_now = time.time()
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_x_mark, batch_y) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                
                pred_mu, pred_log_sigma, true = self._process_one_batch(
                    train_data, batch_x, batch_y, batch_x_mark)
                
                # Train sigma from the beginning with gradual NLL ramp-up + calibration regularizers.
                if epoch < 3:
                    nll_weight = 0.05
                    calib_weight = 0.05
                    spread_weight = 0.02
                elif epoch < 8:
                    nll_weight = 0.20
                    calib_weight = 0.10
                    spread_weight = 0.02
                else:
                    nll_weight = 1.00
                    calib_weight = 0.15
                    spread_weight = 0.01

                base_loss = criterion(pred_mu, true, pred_log_sigma, nll_weight=nll_weight)
                abs_err = torch.abs(pred_mu.detach() - true.detach()).reshape(-1)
                flat_log_sigma = pred_log_sigma.reshape(-1)
                calib_loss = self._sigma_calibration_loss(abs_err, flat_log_sigma)
                spread_loss = self._sigma_spread_loss(flat_log_sigma)

                loss = base_loss + calib_weight * calib_loss + spread_weight * spread_loss
                
                train_loss.append(loss.item())
                
                if (i+1) % 100==0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f} [Joint, nll_w={3:.2f}, cal_w={4:.2f}, spr_w={5:.2f}]".format(
                        i + 1, epoch + 1, loss.item(), nll_weight, calib_weight, spread_weight
                    ))
                    speed = (time.time()-time_now)/iter_count
                    left_time = speed*((self.args.train_epochs - epoch)*train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                
                loss.backward()
                model_optim.step()
            
            print("Epoch: {} cost time: {}".format(epoch+1, time.time()-epoch_time))
            train_loss = np.average(train_loss)
            
            # Vali/Test using the SAME criterion strategy for consistency check (or always NLL for monitoring)
            # Generally, validation metric should stay consistent. Let's use NLL for validation to monitor true objective.
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            
            # Only start Early Stopping after Warm-up (to avoid stopping during transition)
            if epoch >= 5:
                early_stopping(vali_loss, self.model, path)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            adjust_learning_rate(model_optim, epoch+1, self.args)
            
        best_model_path = path+'/'+'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test(self, setting, save_pred = False, inverse = False):
        test_data, test_loader = self._get_data(flag='test')
        self.model.eval()
        
        preds_mu = []
        preds_sigma = []
        trues = []
        
        with torch.no_grad():
            for i, (batch_x, batch_x_mark, batch_y) in enumerate(test_loader):
                pred_mu, pred_log_sigma, true = self._process_one_batch(
                    test_data, batch_x, batch_y, batch_x_mark)
                
                preds_mu.append(pred_mu.detach().cpu().numpy())
                preds_sigma.append(pred_log_sigma.detach().cpu().numpy()) 
                trues.append(true.detach().cpu().numpy())

        preds_mu = np.concatenate(preds_mu, axis=0)
        preds_sigma = np.concatenate(preds_sigma, axis=0)
        trues = np.concatenate(trues, axis=0)

        folder_path = './results/' + setting +'/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        print(f"💾 Saving Test Results to {folder_path}")
        np.save(folder_path+'pred.npy', preds_mu)
        np.save(folder_path+'true.npy', trues)
        np.save(folder_path+'sigma.npy', preds_sigma)

        return

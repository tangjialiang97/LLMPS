from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
from utils.distillationLoss import DistillationLoss
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import torch.nn.functional as F
from exp.ablUtils import * 
from sklearn.utils import resample

warnings.filterwarnings('ignore')

class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args  ):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        
    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args, self.device).float()
        self.is_first = True 
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model
        
    def _get_data(self, flag, vali_test=False):

        data_set, data_loader = data_provider(self.args, flag, vali_test)
        return data_set, data_loader

    def _select_optimizer(self):
        param_dict = [
            {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and '_proj' in n], "lr": 1e-4},
            {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and '_proj' not in n], "lr": self.args.learning_rate}
        ]
        model_optim = optim.Adam([param_dict[1]], lr=self.args.learning_rate)
        loss_optim = optim.Adam([param_dict[0]], lr=self.args.learning_rate)

        return model_optim, loss_optim

    def _select_criterion(self):
        criterion = DistillationLoss(self.args.distill_loss, 
                                     self.args.logits_loss, 
                                     self.args.task_loss, 
                                     self.args.task_name, 
                                     self.args.feature_w, 
                                     self.args.logits_w, 
                                     self.args.task_w)
        return criterion
        
    def train(self, setting):
        print( 'gpu——count1: ', torch.cuda.device_count())
        train_data, train_loader = self._get_data(flag='train')
        if self.args.percent != 100:
            percent = self.args.percent / 100
            # get subset of the data
            # get first 10% of the data
            train_data_subset = torch.utils.data.Subset(train_data, range(int(len(train_data) * percent)))
            train_loader = torch.utils.data.DataLoader(train_data_subset, batch_size=self.args.batch_size, shuffle=True, num_workers=self.args.num_workers)

            print('train_data_subset:', len(train_data_subset))
            print('train_loader:', len(train_loader))
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test', vali_test=True)

        # test_data, test_loader = self._get_data(flag='val')
        # vali_data, vali_loader = self._get_data(flag='test', vali_test=True)
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
            
        time_now = time.time()
    
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        model_optim, loss_optim = self._select_optimizer()
        criterion = self._select_criterion()
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=self.args.tmax, eta_min=1e-8)
        print( 'gpu——count2: ', torch.cuda.device_count())
        
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            # print(epoch, self.device )
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                loss_optim.zero_grad()
                if self.is_first :
                    print(self.args.data_path , batch_x.shape , batch_y.shape)
                    self.is_first = False
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                outputs_dict = self.model(batch_x)
    
                loss = criterion(outputs_dict, batch_y)

    
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()
                loss_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

            if self.args.cos:
                scheduler.step()
                print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
            else:
                adjust_learning_rate(model_optim, epoch + 1, self.args)
                
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        return self.model

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []

        self.model.in_layer.eval()
        self.model.out_layer.eval()
        self.model.time_proj.eval()
        self.model.text_proj.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self.model(batch_x)
                # TODO 目前只是选择时序模态作为最终最终的输出
                outputs_ensemble = outputs['outputs_time']
                # encoder - decoder
                outputs_ensemble = outputs_ensemble[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)

                pred = outputs_ensemble.detach().cpu()
                true = batch_y.detach().cpu()
                # TODO 验证集的损失函数并不包含蒸馏损失
                loss = F.mse_loss(pred, true)

                total_loss.append(loss)

        total_loss = np.average(total_loss)

        self.model.in_layer.train()
        self.model.out_layer.train()
        self.model.time_proj.train()
        self.model.text_proj.train()

        return total_loss

    

    def test(self, setting, test=0, log_fine_name='', ii=-1):
        test_data, test_loader = self._get_data(flag='test')
        # test_data, test_loader = self._get_data(flag='val')
        self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
        preds = []
        trues = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                print(f"Processing batch {i + 1}/{len(test_loader)}...")

                # Move data to GPU (or CPU if no GPU available)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # Model inference
                outputs = self.model(batch_x[:, -self.args.seq_len:, :])
                outputs_ensemble = outputs['outputs_time']

                # Select the last pred_len timesteps
                outputs_ensemble = outputs_ensemble[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :]

                # Append predictions and ground truth
                preds.append(outputs_ensemble)
                trues.append(batch_y)

        # Concatenate predictions and ground truth along batch dimension
        preds = torch.cat(preds, dim=0)  # Shape: (total_batches, pred_len, features)
        trues = torch.cat(trues, dim=0)  # Shape: (total_batches, pred_len, features)

        # Debug: Check for NaN or Inf in tensors
        print(f"NaN in pred: {torch.isnan(preds).any().item()}, Inf in pred: {torch.isinf(preds).any().item()}")
        print(f"NaN in true: {torch.isnan(trues).any().item()}, Inf in true: {torch.isinf(trues).any().item()}")

        # Replace NaN or Inf with 0 in predictions and ground truth
        preds = torch.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        trues = torch.nan_to_num(trues, nan=0.0, posinf=0.0, neginf=0.0)

        # Reshape tensors for metric calculation
        print('test shape1:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape2:', preds.shape, trues.shape)

        # Convert to CPU for metric calculation if using PyTorch metrics
        mae, mse, rmse, mape, mspe = metric(preds.cpu(), trues.cpu())

        print('mse: {}, mae: {}'.format(mse, mae))
        return mae, mse

    def bootstraptest(self, setting, model_dir= None  ):
        _, test_loader = self._get_data(flag='test')
        # print('loading model from ' , model_dir)
        # ETTh1_96_720_llm_to_attnq
        # loaded_state_dict = torch.load(model_dir)
        
        if model_dir is not None : 
            self.model.load_state_dict(torch.load(model_dir), strict=False)
        else:
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
            
        preds = []
        trues = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x[:, -self.args.seq_len:, :])

                outputs_ensemble = outputs['outputs_time']
                
                outputs_ensemble = outputs_ensemble[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :]

                pred = outputs_ensemble.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()

                preds.append(pred)
                trues.append(true)

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        
        return np.mean(np.abs(preds - trues), axis=(1, 2))  ,np.mean((preds - trues) ** 2 , axis=(1, 2))
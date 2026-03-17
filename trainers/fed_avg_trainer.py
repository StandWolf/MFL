
# 先添加这几行代码（放在 train.py 的第一行）
import sys


sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')


import os
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（fed_multimodal/），根据你的路径层级调整 '..' 的数量
# 从 experiment/uci-har/ 向上退两级到 fed_multimodal/
root_dir = os.path.abspath(os.path.join(current_dir, '../../'))
# 把根目录加入 Python 搜索路径
sys.path.append(root_dir)



import collections
import numpy as np
import pandas as pd
import copy, pdb, time, warnings, torch
import torch.nn.functional as F
import random

from torch import nn
from torch.utils import data
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, recall_score

# import optimizer
from .optimizer import FedProxOptimizer

from utils.decoupling_losses import DecouplingLossBuilder

warnings.filterwarnings('ignore')
from .evaluation import EvalMetric


class ClientFedAvg(object):
    def __init__(
        self, 
        args, 
        device, 
        criterion, 
        dataloader, 
        model, 
        label_dict=None,
        num_class=None,
        distill_scheduler=None,  # 新增
        current_epoch=0,         # 新增
        missing_rate=0.0         # 新增
    ):
        self.args = args
        self.model = model
        self.decouple_loss_fn = DecouplingLossBuilder()

        # 蒸馏相关设置
        self.distill_scheduler = distill_scheduler
        self.current_epoch = current_epoch
        self.missing_rate = missing_rate

        # 教师模型（用于蒸馏）- 只有当启用蒸馏时才创建 
        if distill_scheduler and getattr(args, 'en_distill', False):
                self.teacher_model = copy.deepcopy(model)
                self.teacher_model.eval()
        else:
                self.teacher_model = None

    
        self.device = device
        self.criterion = criterion
        self.dataloader = dataloader
        self.multilabel = True if args.dataset == 'ptb-xl' else False


        
        
    def get_parameters(self):
        # Return model parameters
        return self.model.state_dict()
    
    def get_model_result(self):
        # Return model results
        return self.result
    
    def get_test_true(self):
        # Return test labels
        return self.test_true
    
    def get_test_pred(self):
        # Return test predictions
        return self.test_pred
    
    def get_train_groundtruth(self):
        # Return groundtruth used for training
        return self.train_groundtruth

    def update_weights(self):
        # Set mode to train model
        self.model.train()
        # 获取动态蒸馏参数
        if self.distill_scheduler and getattr(self.args, 'en_distill', False):
            alpha, T = self.distill_scheduler.get_params(self.current_epoch, self.missing_rate)
        else:
            alpha, T = 0.0, 1.0

        # initialize eval
        self.eval = EvalMetric(self.multilabel)
        
        # optimizer
        if self.args.fed_alg in ['fed_avg', 'fed_opt']:
            optimizer = torch.optim.SGD(
                self.model.parameters(), 
                lr=self.args.learning_rate,
                momentum=0.9,
                weight_decay=1e-5
            )
        else:
            optimizer = FedProxOptimizer(
                self.model.parameters(), 
                lr=self.args.learning_rate,
                momentum=0.9,
                weight_decay=1e-5,
                mu=self.args.mu
            )
            
        # last global model
        last_global_model = copy.deepcopy(self.model)
        
        for iter in range(int(self.args.local_epochs)):
            for batch_idx, batch_data in enumerate(self.dataloader):
                if self.args.dataset == 'extrasensory' and batch_idx > 20: continue
                self.model.zero_grad()
                optimizer.zero_grad()

                if self.args.modality == "multimodal":
                    x_a, x_b, l_a, l_b, y = batch_data
                    x_a, x_b, y = x_a.to(self.device), x_b.to(self.device), y.to(self.device)
                    l_a, l_b = l_a.to(self.device), l_b.to(self.device)
                    
                    # forward
                    outputs, _, feats = self.model(x_a.float(), x_b.float(), l_a, l_b)

                    # 教师前向传播（如果启用蒸馏）
                    t_outputs = None
                    if self.teacher_model is not None and alpha > 0:
                        with torch.no_grad():
                            t_outputs, _ , feats= self.teacher_model(x_a.float(), x_b.float(), l_a, l_b)
                else:
                    x, l, y = batch_data
                    x, l, y = x.to(self.device), l.to(self.device), y.to(self.device)
                    
                    # forward
                    outputs, _ , feats= self.model(
                        x.float(), l
                    )

                # 1. 基础任务损失
                # 计算任务损失（保持原有逻辑）
                if not self.multilabel: 
                    soft_outputs = torch.log_softmax(outputs, dim=1)
                    loss_task = self.criterion(soft_outputs, y)
                else:
                    loss_task = self.criterion(outputs, y)
                

                # 计算蒸馏损失（新增）
                loss_distill = 0
                if t_outputs is not None and alpha > 0:
                    # 关键：使用原始logits计算蒸馏损失
                    p_s = F.log_softmax(outputs / T, dim=1)  # 学生logits
                    p_t = F.softmax(t_outputs / T, dim=1)    # 教师logits
                    loss_distill = F.kl_div(p_s, p_t, reduction='batchmean') * (T**2)
                
                # 2. 解耦损失计算
                loss_decouple = 0
                if self.args.en_decouple:
                    # (1) 共享特征对齐损失：Acc_shared 应该接近 Gyro_shared
                    l_sim = self.decouple_loss_fn.get_similarity_loss(feats["acc_shared"], feats["gyro_shared"])
                    
                    # (2) 正交损失：Shared 应该与 Private-Effective 正交
                    l_orth_a = self.decouple_loss_fn.get_orthogonality_loss(feats["acc_shared"], feats["acc_pe"])
                    l_orth_b = self.decouple_loss_fn.get_orthogonality_loss(feats["gyro_shared"], feats["gyro_pe"])
                    
                    # (3) 无效特征惩罚：Ineffective 支路不应包含任务信息（限制其范数）
                    l_noise = torch.mean(torch.norm(feats["acc_pi"], p=2, dim=1)) + torch.mean(torch.norm(feats["gyro_pi"], p=2, dim=1))
                    
                    loss_decouple = self.args.gamma_sim * l_sim + \
                                    self.args.gamma_orth * (l_orth_a + l_orth_b) + \
                                    self.args.gamma_noise * l_noise
                
                
                # 组合损失
                if alpha > 0:
                    loss = (1 - alpha) * loss_task + alpha * loss_distill + loss_decouple
                else:
                    loss = loss_task
  

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                optimizer.step()
                
                
                # save results
                # 记录结果（保持原有逻辑）
                if not self.multilabel: 
                    self.eval.append_classification_results(
                        y, 
                        torch.log_softmax(outputs, dim=1),  # 注意这里要用log_softmax
                        loss_task
                    )
                else:
                    self.eval.append_multilabel_results(y, outputs, loss_task)
                
        # epoch train results
        if not self.multilabel:
            self.result = self.eval.classification_summary()
        else:
            self.result = self.eval.multilabel_summary()

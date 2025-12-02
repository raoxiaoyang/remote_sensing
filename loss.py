import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DSCLoss(nn.Module):

    def __init__(self):
        super(DSCLoss, self).__init__()
  

    def forward(self, x, x1_recon, z1, z1_recon, self_expression1, x2_recon, z2, z2_recon, self_expression2, weight_coef, weight_selfExp):
        loss_ae1 = F.mse_loss(x1_recon, x, reduction='mean')
        loss_ae2 = F.mse_loss(x2_recon, x, reduction='mean')
        loss_ae = loss_ae1 + loss_ae2

        loss_coef1 = torch.mean(self_expression1 ** 2) + torch.mean(self_expression1.diagonal() ** 2)
        loss_coef2 = torch.mean(self_expression2 ** 2) + torch.mean(self_expression2.diagonal() ** 2)
        loss_coef = loss_coef1 + loss_coef2
        
        loss_selfExp1 = F.mse_loss(z1_recon, z1, reduction='mean')
        loss_selfExp2 = F.mse_loss(z2_recon, z2, reduction='mean')
        loss_selfExp = loss_selfExp1 + loss_selfExp2

        loss = loss_ae + weight_coef * loss_coef + weight_selfExp * 0.5 * loss_selfExp

        return loss


class ClusterLoss(nn.Module):

    def __init__(self):
        super(ClusterLoss, self).__init__()
        self.KL_loss_function = nn.KLDivLoss(reduction='batchmean')

    def forward(self, soft_label1, soft_label2, p_distribution):
        loss1 = self.KL_loss_function(soft_label1, p_distribution)
        loss2 = self.KL_loss_function(soft_label2, p_distribution)
        loss = loss1 + loss2
        return loss

def ranking_statistics(s, K, symetric=False):
    self_expression = s.detach()
    if symetric:
        self_expression = self_expression - torch.diagflat(torch.diagonal(self_expression))
    s_sort, indices = torch.topk(self_expression, K, dim=1)    
    s_sort_min, _ = torch.min(s_sort, 1)
    mask = torch.greater(self_expression, s_sort_min.unsqueeze(1)) 
    mask = mask.to(torch.float32).fill_diagonal_(1)
    se = s.clone()

    s = se + torch.finfo(torch.float32).tiny * torch.ones_like(s)
    s_mask = (s / s.detach()) * mask.to(s.device)

    psim = torch.matmul(s_mask, s_mask.T) / K 
    return psim


class RankingLoss(nn.Module):
    def __init__(self):
        super(RankingLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss(reduction = "mean")

    def forward(self, z1, z2, s, lambda1, lambda2, neg, lambda4, k ,theta):
        z1 = z1 / torch.norm(z1, dim=-1, keepdim=True)
        z2 = z2 / torch.norm(z2, dim=-1, keepdim=True)
        simz = torch.mm(z1, z2.T)

        ranking_z = ranking_statistics(simz, K=k, symetric=True)
        filter_z = torch.where(ranking_z > theta, torch.ones_like(ranking_z), torch.zeros_like(ranking_z))
        b = ranking_z.clone()
        ranking_z = b + torch.finfo(torch.float32).tiny * torch.ones_like(ranking_z)
        ranking_z_cut = (ranking_z / ranking_z.detach()) * filter_z

        sims = (abs(s) + abs(s.t())) / 2
        
        psim = ranking_statistics(sims, K=k, symetric=True)
        mval, _ = sims.max(dim=1)  
        mval = mval.unsqueeze(dim=1)
        sims1 = sims / mval.repeat(1, sims.size(1)) 

        filter_s = torch.where(psim > theta, torch.ones_like(psim), torch.zeros_like(psim))
        a = psim.clone()
        psim = a + torch.finfo(torch.float32).tiny * torch.ones_like(psim)
        psim_cut = (psim / psim.detach()) * filter_s


        loss1 = self.criterion(ranking_z_cut.detach(), sims1)
        loss2 = self.criterion(psim_cut.detach(), simz)

        label = (psim_cut.detach() + ranking_z_cut.detach())/2

        loss3 = self.criterion(ranking_z, label)
        loss4 = self.criterion(psim, label)

        loss = lambda1*loss1 + lambda2*loss2 + neg*loss3 + lambda4*loss4

        return loss, simz, ranking_z, ranking_z_cut, psim, psim_cut

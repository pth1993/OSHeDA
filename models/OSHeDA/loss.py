import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict


# class MMD_loss(nn.Module):
#     def __init__(self, device):
#         super(MMD_loss, self).__init__()
#         self.device = device

#     def compute_kernel(self, x, y):
#         dim = x.size(1)
#         assert dim == y.size(1)
#         kernel_input = (x.unsqueeze(1) - y.unsqueeze(0)).pow(2).mean(2) / float(dim)
#         return torch.exp(-kernel_input)  # (x_size, y_size)

#     def compute_mmd(self, x, y):
#         x_kernel = self.compute_kernel(x, x)
#         y_kernel = self.compute_kernel(y, y)
#         xy_kernel = self.compute_kernel(x, y)
#         mmd = x_kernel.mean() + y_kernel.mean() - 2 * xy_kernel.mean()
#         return mmd

#     def forward(self, x, y):
#         return self.compute_mmd(x, y)

class MMD_loss(nn.Module):
    def __init__(self, device):
        super(MMD_loss, self).__init__()
        self.device = device

    def compute_mmd(self, x, y):
        mmd = nn.MSELoss(size_average=False)(x.mean(dim=0), y.mean(dim=0))
        return mmd

    def forward(self, x, y):
        return self.compute_mmd(x, y)


class CMMD_loss(MMD_loss):
    def __init__(self, device):
        super(CMMD_loss, self).__init__(device)
    
    def forward(self, x, y, x_label, y_label, configuration):
        num_label = configuration['class_number'] - 1
        mmd = 0.
        for label in range(num_label):
            mmd = mmd + self.compute_mmd(x[x_label == label], y[y_label == label])
        return mmd


def CE_loss_func(prediction, true_labels, ce_temperature=1.0):
    celoss_criterion = nn.CrossEntropyLoss()
    return celoss_criterion(prediction / ce_temperature, true_labels)


def MMD_loss_func(source_learned_features, target_learned_features):
    mmd_criterion = MMD_loss(device=source_learned_features.device)
    return mmd_criterion(source_learned_features, target_learned_features)


def CMMD_loss_func(source_learned_features, target_learned_features, source_labels, target_labels, configuration):
    cmmd_criterion = CMMD_loss(device=source_learned_features.device)
    return cmmd_criterion(source_learned_features, target_learned_features, source_labels, target_labels, configuration)


def MMDW_loss_func(source_learned_features, target_learned_features, pseudo_learned_features, output_softmax, class_type):
    unknown_prob = output_softmax[:, -1].unsqueeze(1)
    known_prob = torch.sum(output_softmax[:, :-1], dim=1).unsqueeze(1)
    source_mean = torch.mean(source_learned_features, 0)
    if class_type == 'known':
        pseudo_learned_features = pseudo_learned_features * known_prob
        target_mean = (pseudo_learned_features.sum(dim=0) + target_learned_features.sum(dim=0)) / (known_prob.sum() + target_learned_features.shape[0])
        loss = torch.sum(torch.pow(source_mean - target_mean, 2))
    elif class_type == 'unknown':
        pseudo_learned_features = pseudo_learned_features * unknown_prob
        target_unk_mean = pseudo_learned_features.sum(dim=0) / unknown_prob.sum()
        target_knw_mean = torch.mean(target_learned_features, 0)
        loss = (torch.sum(torch.pow(source_mean - target_unk_mean, 2)) + torch.sum(torch.pow(target_knw_mean - target_unk_mean, 2))) / 2
    return loss

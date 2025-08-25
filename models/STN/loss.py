import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict


def classification_loss_func(prediction, true_labels, ce_temperature=1.0):
    celoss_criterion = nn.CrossEntropyLoss()
    return celoss_criterion(prediction / ce_temperature, true_labels)


def mmd_loss_func(xs, xl, xu, ys, yl, pseudo_yu, class_number, nu, t0):
    xt = torch.cat([xl, xu], 0)
    d = xt.shape[1]
    mean_xs = torch.mean(xs, 0)
    mean_xt = torch.mean(xt, 0)
    margin_loss = torch.sum(torch.pow(mean_xs - mean_xt, 2))
    #---------------------------------------#
    temp = torch.ones((nu,1), dtype=torch.float32)*t0
    if torch.cuda.is_available():
        temp = temp.to('cuda')
    delta = temp.reshape(-1,1)
    #---------------------------------------#
    # xs_label = torch.argmax(ys,1)
    # xl_label = torch.argmax(yl,1)
    conditional_loss = torch.tensor(0., dtype=torch.float32)
    if torch.cuda.is_available():
        conditional_loss = conditional_loss.to('cuda')
    for k in range(class_number):
        xs_k = xs[ys == k]
        xl_k = xl[yl == k]
        #---------------------------------#
        # if xs_k.shape[0] == 0 or xl_k.shape[0] == 0:
        #     continue
        mean_xs_k = torch.mean(xs_k, 0)
        #---------------------------------#
        sum_xl_k = torch.sum(xl_k, 0)
        weight = pseudo_yu[:,k].reshape(-1,1)*delta
        weight_xu_k = xu*weight
        sum_xu_k = torch.sum(weight_xu_k, 0).reshape(1,-1)
        nl_k = xl_k.shape[0]
        nu_k = torch.sum(weight)
        mean_xt_k = (sum_xl_k+sum_xu_k)/(nl_k+nu_k)
        #---------------------------------#
        conditional_loss += torch.sum(torch.pow(mean_xs_k - mean_xt_k, 2))
    mmd_loss = margin_loss + conditional_loss
    return margin_loss, conditional_loss, mmd_loss


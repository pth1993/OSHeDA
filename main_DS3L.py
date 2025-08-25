import numpy as np
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from models.DS3L.basenet import Prototypical
from models.DS3L.wideresnet import WNet
import random
from pathlib import Path
from utils import get_config, save_model, save_result
from dataset import OSHeDADataset, NUSDataset, MRTDataset
import datetime

import argparse
import math
import time

import os


parser = argparse.ArgumentParser(
description='deep semi-supervised learning for unseen-class unlabeled data')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--setting', type=str)

#optimization
parser.add_argument('--iterations', type=int, default=1000)
parser.add_argument('--lr_decay_iter', type=int, default=4000)
parser.add_argument('--lr_decay_factor', type=float, default=0.2)
parser.add_argument('--warmup', type=int, default=2000)
parser.add_argument('--meta_lr', type=float, default=0.001)
parser.add_argument('--lr_wnet', type=float, default=6e-5) # this parameter need to be carefully tuned for different settings


args = parser.parse_args()

args.d_common = 256
args.optimizer = 'Adam'
args.lr = 0.001
args.time_string = datetime.datetime.strftime(datetime.datetime.now(), '%Y-%m-%d %H-%M-%S')
args.layer = 'double'

# parameter initialization
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if args.gpu != 'osc':
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MSE_Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, model, mask):
        y_hat = model(x)
        if type(y_hat) == tuple:
            y_hat = y_hat[0]
        return (F.mse_loss(y_hat.softmax(1), y.softmax(1).detach(), reduction='none').mean(1)*mask)

def build_model(configuration, args):
    model = Prototypical(configuration['d_input'], args.d_common, configuration['class_number'], args.layer)
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def test(model, configuration, srctar, tgt_l_dataset, tgt_u_dataset):
    model.eval()
    if srctar == 'labeled_target':
        N = configuration['nl']
        feature, label = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()
    elif srctar == 'unlabeled_target':
        N = configuration['nu']
        feature, label = torch.from_numpy(tgt_u_dataset.data['ft']).float(), torch.from_numpy(tgt_u_dataset.data['lb']).long()
    else:
        raise Exception('Parameter srctar invalid! ')

    with torch.no_grad():
        if torch.cuda.is_available():
            feature, label = feature.cuda(), label.cuda()
        classifier_output, _ = model(feature)
        if srctar in ['labeled_target']:
            _ , pred = torch.max(classifier_output.data, 1)
            acc = 0.
            for i in range(configuration['class_number']):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                acc += (float(n_correct) / sum(idx) * 100.).item()
            acc /= configuration['class_number']
            return acc
        else:
            logit , pred = torch.max(classifier_output.data, 1)
            _, indices = torch.sort(logit, 0)
            idx = int(len(indices) * configuration['lamda'])
            indices = indices[:idx]
            pred[indices] = configuration['class_number']
            os = 0.
            for i in range(configuration['class_number']):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                os += (float(n_correct) / sum(idx) * 100.).item()
            os /= configuration['class_number']
            idx = (label == configuration['class_number'])
            n_correct = (pred[idx] == label[idx]).sum().item()
            unk = (float(n_correct) / sum(idx) * 100.).item()
            hos = 2 * os * unk / (os + unk)
            return hos, os, unk

def bi_train(model, tgt_l_dataset, tgt_u_dataset, optimizer, ssl_obj, configuration, args):
    best_hos = -float('inf')
    best_val_score = -float('inf')
    acc_labeled_tar_list = []
    hos_unlabeled_tar_list = []

    wnet = WNet(configuration['class_number'], 100, 1).to(device)
    wnet.train()
    optimizer_wnet = torch.optim.Adam(wnet.params(), lr=args.lr_wnet)

    t = time.time()
    iteration = 0
    for epoch in range(args.iterations):
        #load data
        iteration += 1
        l_features, l_labels = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()
        u_features, u_labels = torch.from_numpy(tgt_u_dataset.data['ft']).float(), torch.from_numpy(tgt_u_dataset.data['lb']).long()
        if torch.cuda.is_available():
            l_features, l_labels = l_features.cuda(), l_labels.cuda()
            u_features, u_labels = u_features.cuda(), u_labels.cuda()

        model.train()
        meta_net = build_model(configuration, args)
        meta_net.load_state_dict(model.state_dict())

        # cat labeled and unlabeled data
        labels = torch.cat([l_labels, u_labels], 0)
        labels[-len(u_labels):] = -1 #unlabeled mask
        unlabeled_mask = (labels == -1).float()
        features = torch.cat([l_features, u_features], 0)

        #coefficient for unsupervised loss
        coef = 10.0 * math.exp(-5 * (1 - min(iteration / args.warmup, 1)) ** 2)

        out, _ = meta_net(features)
        ssl_loss = ssl_obj(features, out.detach(), meta_net, unlabeled_mask)

        cost_w = torch.reshape(ssl_loss[len(l_labels):], (len(ssl_loss[len(l_labels):]), 1))

        weight = wnet(out.softmax(1)[len(l_labels):])
        norm = torch.sum(weight)

        cls_loss = F.cross_entropy(out, labels, reduction='none', ignore_index=-1).mean()
        if norm != 0:
            loss_hat = cls_loss + coef * (torch.sum(cost_w * weight) / norm + ssl_loss[:len(l_labels)].mean())
        else:
            loss_hat = cls_loss + coef * (torch.sum(cost_w * weight) + ssl_loss[:len(l_labels)].mean())

        meta_net.zero_grad()
        grads = torch.autograd.grad(loss_hat, (meta_net.params()), create_graph=True)
        meta_net.update_params(lr_inner=args.meta_lr, source_params=grads)
        del grads

        #compute upper level objective
        y_g_hat, _ = meta_net(l_features)
        l_g_meta = F.cross_entropy(y_g_hat, l_labels)

        optimizer_wnet.zero_grad()
        l_g_meta.backward()
        optimizer_wnet.step()

        out, _ = model(features)

        ssl_loss = ssl_obj(features, out.detach(), model, unlabeled_mask)
        cls_loss = F.cross_entropy(out, labels, reduction='none', ignore_index=-1).mean()
        cost_w = torch.reshape(ssl_loss[len(l_labels):], (len(ssl_loss[len(l_labels):]), 1))
        with torch.no_grad():
            weight = wnet(out.softmax(1)[len(l_labels):])
            norm = torch.sum(weight)

        if norm != 0:
            loss = cls_loss + coef * (torch.sum(cost_w * weight) / norm + ssl_loss[:len(l_labels)].mean())
        else:
            loss = cls_loss + coef * (torch.sum(cost_w * weight) + ssl_loss[:len(l_labels)].mean())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
            
        acc_labeled_tar = test(model, configuration, 'labeled_target', tgt_l_dataset, tgt_u_dataset)
        hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = test(model, configuration, 'unlabeled_target', tgt_l_dataset, tgt_u_dataset)
        time_cost = time.time() - t
        print('ACC -> ', end='')
        print('Epoch: [{}/{}], {:.1f}s, LTar acc: {:.4f}%, UTar HOS: {:.4f}%, OS: {:.4f}%, UNK: {:.4f}%'.format(
            epoch, args.iterations, time_cost, acc_labeled_tar, hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))
        t = time.time()

        acc_labeled_tar_list.append(acc_labeled_tar)
        hos_unlabeled_tar_list.append((hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

        val_score = acc_labeled_tar
        if best_val_score < val_score:
            best_val_score = val_score
            best_val_score_idx = epoch
            save_model(model, model_dir, 'val', args.setting, args.seed)

        if best_hos < hos_unlabeled_tar:
            best_hos = hos_unlabeled_tar
            best_hos_idx = epoch
            save_model(model, model_dir, 'test', args.setting, args.seed)

    # end for max_epoch
    print('Best Test HOS at epoch %d: %.4f - %.4f- %.4f' % (best_hos_idx, *hos_unlabeled_tar_list[best_hos_idx]))
    save_result(hos_unlabeled_tar_list[best_val_score_idx], hos_unlabeled_tar_list[best_hos_idx], score_dir, args.setting, args.seed)


def main(): 
    config = get_config()[args.setting]
    dataset = args.setting.split('_')[0]

    if dataset in ['BT', 'ImageCLEF', 'OfficeCaltech', 'Wikipedia']:
        tgt_l_dataset = OSHeDADataset(config, 'tgt_l', args.seed, 'l2')
        tgt_u_dataset = OSHeDADataset(config, 'tgt_u', args.seed, 'l2')
    elif dataset == 'MRT':
        tgt_l_dataset = MRTDataset(config, 'tgt_l', args.seed, 'l2')
        tgt_u_dataset = MRTDataset(config, 'tgt_u', args.seed, 'l2')
    elif dataset == 'NUSIMAGE':
        tgt_l_dataset = NUSDataset(config, 'tgt_l', args.seed, 'l2')
        tgt_u_dataset = NUSDataset(config, 'tgt_u', args.seed, 'l2')
    
    configuration = {'nl': len(tgt_l_dataset.data['lb']), 
                    'nu': len(tgt_u_dataset.data['lb']), 'nt': len(tgt_l_dataset.data['lb']) + len(tgt_u_dataset.data['lb']), 
                    'class_number': config['unk_idx'], 'labeled_amount': len(tgt_l_dataset.data['lb']) // config['unk_idx'], 
                    'd_input': tgt_l_dataset.data['ft'].shape[1], 'lamda': config['lamda']}

    model = build_model(configuration=configuration, args=args)

    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.params(), lr=args.lr)
    elif args.optimizer == 'mSGD':
        optimizer = torch.optim.SGD(model.params(), lr=args.lr, momentum=0.9,
                                weight_decay=0.001, nesterov=True)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.params(), lr=args.lr, betas=(0.9, 0.99))

    U_Loss = MSE_Loss()
    bi_train(model, tgt_l_dataset, tgt_u_dataset, optimizer, U_Loss, configuration, args)

if __name__ == '__main__':
    model_dir = 'saved_model/DS3L'
    score_dir = 'output/DS3L'
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(score_dir).mkdir(parents=True, exist_ok=True)

    main()

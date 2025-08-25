import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.SPL.basenet import Prototypical
import random
from pathlib import Path
from utils import get_config, save_model, save_result
from dataset import OSHeDADataset, NUSDataset, MRTDataset
import datetime

import argparse
import time

import os


parser = argparse.ArgumentParser(
description='deep semi-supervised learning for unseen-class unlabeled data')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--setting', type=str)



args = parser.parse_args()

args.nepoch = 1000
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
        classifier_output = model(feature)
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

@torch.no_grad()    
def pseudo_labeling(model, u_target_feature):
    if len(u_target_feature) == 0:
        return torch.empty(0), torch.empty(0)
    with torch.no_grad():
        u_target_output = model(input_feature=u_target_feature)
        prob = F.softmax(u_target_output, dim=1)
        max_prob = torch.max(prob, dim=1)[0]
        sel_idx = max_prob > 0
        pseudo_l = torch.argmax(prob, dim=1)[sel_idx]
    return sel_idx, pseudo_l

def train(model, optimizer, configuration, tgt_l_dataset, tgt_u_dataset):
    best_hos = -float('inf')
    best_val_score = -float('inf')
    acc_labeled_tar_list = []
    hos_unlabeled_tar_list = []
    criterion = nn.CrossEntropyLoss().to(device)
    pseudo_feature, pseudo_label = torch.empty(0), torch.empty(0)
    # training
    for epoch in range(args.nepoch):
        start_time = time.time()
        model.train()
        optimizer.zero_grad()
        # prepare data
        l_target_feature, l_target_label = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()
        u_target_feature, u_target_label = torch.from_numpy(tgt_u_dataset.data['ft']).float(), torch.from_numpy(tgt_u_dataset.data['lb']).long()
        if pseudo_feature.size(0) > 0:
            l_target_feature, l_target_label = l_target_feature.to(pseudo_feature.device), l_target_label.to(pseudo_label.device)
            l_target_feature, l_target_label = torch.cat((l_target_feature, pseudo_feature), 0), torch.cat((l_target_label, pseudo_label), 0)
        
        if torch.cuda.is_available():
            l_target_feature, l_target_label = l_target_feature.cuda(), l_target_label.cuda()
            u_target_feature = u_target_feature.cuda()
        # forward propagation
        l_target_output = model(input_feature=l_target_feature)

        # ========================labeled data loss============================
        # labeled source data
        # CrossEntropy loss
        cls_loss = criterion(l_target_output, l_target_label)
        cls_loss.backward()
        if epoch % 10 == 0:
            print('Use source CE loss: %.4f' % (cls_loss.item()))

        # backward propagation
        optimizer.step()
        optimizer.zero_grad()

        # Testing Phase
        acc_labeled_tar = test(model, configuration, 'labeled_target', tgt_l_dataset, tgt_u_dataset)
        hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = test(model, configuration, 'unlabeled_target', tgt_l_dataset, tgt_u_dataset)
        end_time = time.time()
        print('ACC -> ', end='')
        print('Epoch: [{}/{}], {:.1f}s, LTar acc: {:.4f}%, UTar HOS: {:.4f}%, OS: {:.4f}%, UNK: {:.4f}%'.format(
            epoch, args.nepoch, end_time - start_time, acc_labeled_tar, hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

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
        
        sel_idx, pseudo_label_ = pseudo_labeling(model, u_target_feature)
        if sel_idx.size(0) != 0:
            pseudo_feature = u_target_feature[sel_idx]
            pseudo_label = pseudo_label_
        else:
            pseudo_feature, pseudo_label = torch.empty(0), torch.empty(0)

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
    
    model = Prototypical(configuration['d_input'], args.d_common, configuration['class_number'], args.layer)
    if torch.cuda.is_available():
        model = model.cuda()
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    elif args.optimizer == 'mSGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=0.001, nesterov=True)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    train(model, optimizer, configuration, tgt_l_dataset, tgt_u_dataset)

if __name__ == '__main__':
    model_dir = 'saved_model/SPL'
    score_dir = 'output/SPL'
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(score_dir).mkdir(parents=True, exist_ok=True)

    main()

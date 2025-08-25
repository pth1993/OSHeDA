import os
import time
import argparse
import warnings
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import numpy as np
import torch.nn as nn
from sklearn.svm import SVC
from models.OSHeDA.model import Prototypical, Discriminator
from models.OSHeDA.loss import CE_loss_func, MMD_loss_func, CMMD_loss_func, MMDW_loss_func
from models.OSHeDA.utils import get_pseudo_data, test_warmup
from dataset import OSHeDADataset, NUSDataset, MRTDataset
from utils import get_config, save_model, save_result
import random
import torch.multiprocessing
from pathlib import Path
torch.multiprocessing.set_sharing_strategy('file_system')
warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser(
description='Representation Learning for Open-set Hetereogeneous Domain Adaptation')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--setting', type=str)


args = parser.parse_args()

args.nepoch = 1000
args.warmup_epoch = 50
args.d_common = 256
args.optimizer = 'Adam'
args.lr = 0.001

args.layer = 'double'
args.prototype = 'three'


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

model_dir = 'saved_model/OSHeDA'
score_dir = 'output/OSHeDA'
Path(model_dir).mkdir(parents=True, exist_ok=True)
Path(score_dir).mkdir(parents=True, exist_ok=True)

config = get_config()[args.setting]

dataset = args.setting.split('_')[0]

if dataset in ['BT', 'ImageCLEF', 'OfficeCaltech', 'Wikipedia']:
    src_dataset = OSHeDADataset(config, 'src', args.seed, 'l2')
    tgt_l_dataset = OSHeDADataset(config, 'tgt_l', args.seed, 'l2')
    tgt_u_dataset = OSHeDADataset(config, 'tgt_u', args.seed, 'l2')
elif dataset == 'MRT':
    src_dataset = MRTDataset(config, 'src', args.seed, 'l2')
    tgt_l_dataset = MRTDataset(config, 'tgt_l', args.seed, 'l2')
    tgt_u_dataset = MRTDataset(config, 'tgt_u', args.seed, 'l2')
elif dataset == 'NUSIMAGE':
    src_dataset = NUSDataset(config, 'src', args.seed, 'l2')
    tgt_l_dataset = NUSDataset(config, 'tgt_l', args.seed, 'l2')
    tgt_u_dataset = NUSDataset(config, 'tgt_u', args.seed, 'l2')

configuration = {'ns': len(src_dataset.data['lb']), 'nl': len(tgt_l_dataset.data['lb']), 
                'nu': len(tgt_u_dataset.data['lb']), 'nt': len(tgt_l_dataset.data['lb']) + len(tgt_u_dataset.data['lb']), 
                'class_number': config['n_labels'], 'labeled_amount': len(tgt_l_dataset.data['lb']) // config['unk_idx'], 
                'd_source': src_dataset.data['ft'].shape[1], 'd_target': tgt_l_dataset.data['ft'].shape[1], 'lamda': config['lamda'], 'device': device}


model = Prototypical(configuration['d_source'], configuration['d_target'], args.d_common, configuration['class_number'], args.layer)

if torch.cuda.is_available():
    model = model.cuda()
if args.optimizer == 'SGD':
    optimizer = optim.SGD(model.parameters(), lr=args.lr)
elif args.optimizer == 'mSGD':
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                            weight_decay=0.001, nesterov=True)
elif args.optimizer == 'Adam':
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))


# training
best_hos = -float('inf')
best_val_score = -float('inf')
acc_src_list = []
acc_labeled_tar_list = []
hos_unlabeled_tar_list = []

# prepare data
source_feature, source_label = torch.from_numpy(src_dataset.data['ft']).float().to(device), torch.from_numpy(src_dataset.data['lb']).long().to(device)
l_target_feature, l_target_label = torch.from_numpy(tgt_l_dataset.data['ft']).float().to(device), torch.from_numpy(tgt_l_dataset.data['lb']).long().to(device)
u_target_feature, u_target_label = torch.from_numpy(tgt_u_dataset.data['ft']).float().to(device), torch.from_numpy(tgt_u_dataset.data['lb']).long().to(device)

lamda = (len(l_target_label) + len(u_target_label[u_target_label != (configuration['class_number'] - 1)])) / (len(l_target_label) + len(u_target_label))

source_u_label = torch.ones_like(source_label) * (configuration['class_number'] - 1)
target_u_label = torch.ones_like(torch.cat((l_target_label, u_target_label))) * (configuration['class_number'] - 1)


for epoch in range(args.nepoch):
    start_time = time.time()
    model.train()
    optimizer.zero_grad()
    loss = 0.
    if epoch < args.warmup_epoch:
        source_output, source_learned_feature = model(input_feature=source_feature)
        l_target_output, l_target_learned_feature = model(input_feature=l_target_feature)
        u_target_output, u_target_learned_feature = model(input_feature=u_target_feature)

        ce_loss = CE_loss_func(source_output, source_label) + CE_loss_func(l_target_output, l_target_label)

        if epoch % 10 == 0:
            print('CE Loss {:.4f}%'.format(ce_loss.item()))
        
        loss += ce_loss
        loss.backward()
        optimizer.step()

        acc_src = test_warmup(model, configuration, 'source', source_feature, source_label)
        acc_labeled_tar = test_warmup(model, configuration, 'labeled_target', l_target_feature, l_target_label)
        hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = test_warmup(model, configuration, 'unlabeled_target', u_target_feature, u_target_label, True)

        end_time = time.time()
        print('ACC {} -> ', end='')
        print('Epoch: [{}/{}], {:.1f}s, Src acc: {:.4f}%, LTar acc: {:.4f}%, UTar HOS: {:.4f}%, OS: {:.4f}%, UNK: {:.4f}%'.format(
            epoch, args.nepoch, end_time - start_time, acc_src, acc_labeled_tar, hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

    else:
        if epoch == args.warmup_epoch:
            if args.optimizer == 'SGD':
                optimizer = optim.SGD(model.parameters(), lr=args.lr)
            elif args.optimizer == 'mSGD':
                optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                        weight_decay=0.001, nesterov=True)
            elif args.optimizer == 'Adam':
                optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
        source_output, source_learned_feature = model(input_feature=source_feature)
        l_target_output, l_target_learned_feature = model(input_feature=l_target_feature)
        u_target_output, u_target_learned_feature = model(input_feature=u_target_feature)

        threshold = 1.5 / configuration['class_number'] if dataset == 'MRT' else 0.

        pseudo_output, pseudo_learned_feature, pseudo_feature, pseudo_idx = get_pseudo_data(
            u_target_output, u_target_label, u_target_learned_feature, u_target_feature, configuration, threshold=threshold)

        ce_loss_src = CE_loss_func(source_output, source_label)
        ce_loss_labeled_tar = CE_loss_func(l_target_output, l_target_label)

        if epoch % 10 == 0:
            print('CE Loss Src: {:.4f}, CE Loss LTar: {:.4f}'.format(ce_loss_src.item(), ce_loss_labeled_tar.item()))
        loss += (lamda * ce_loss_src + ce_loss_labeled_tar)

        mmdk_loss = MMD_loss_func(source_learned_feature, torch.cat([l_target_learned_feature, pseudo_learned_feature[pseudo_output != (configuration['class_number'] - 1)]]))

        if epoch % 10 == 0:
            print('MMD Known Loss: {:.4f}'.format(mmdk_loss.item()))
        
        loss += 0.1 * mmdk_loss

        cmmd_loss = CMMD_loss_func(source_learned_feature, torch.cat([l_target_learned_feature, pseudo_learned_feature[pseudo_output != (configuration['class_number'] - 1)]]), 
                                   source_label, torch.cat([l_target_label, pseudo_output[pseudo_output != (configuration['class_number'] - 1)]]), configuration)

        if epoch % 10 == 0:
            print('CMMD Known Loss: {:.4f}'.format(cmmd_loss.item()))
        
        loss += 0.1 * cmmd_loss

        mmdu_loss = MMD_loss_func(torch.cat([source_learned_feature, l_target_learned_feature]), pseudo_learned_feature[pseudo_output == (configuration['class_number'] - 1)])

        if epoch % 10 == 0:
            print('MMD Unknown Loss: {:.4f}'.format(mmdu_loss.item()))

        loss -= 0.1 * mmdu_loss
        
        unk_target_loss = CE_loss_func(torch.cat((l_target_output, u_target_output)), target_u_label)
        unk_source_loss = CE_loss_func(source_output, source_u_label)

        osd_loss = unk_target_loss - lamda * unk_source_loss
        osd_loss = torch.clamp(osd_loss, min=0)

        if epoch % 10 == 0:
            print('Unk Target Loss: {:.4f}, Unk Source Loss: {:.4f}'.format(unk_target_loss.item(), unk_source_loss.item()))
            print('OSD Loss: ', osd_loss.item())

        loss += osd_loss

        loss.backward()
        optimizer.step()

        acc_src = test_warmup(model, configuration, 'source', source_feature, source_label)
        acc_labeled_tar = test_warmup(model, configuration, 'labeled_target', l_target_feature, l_target_label)
        hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = test_warmup(model, configuration, 'unlabeled_target', u_target_feature, u_target_label, False)
        end_time = time.time()
        print('ACC -> ', end='')
        print('Epoch: [{}/{}], {:.1f}s, Src acc: {:.4f}%, LTar acc: {:.4f}%, UTar HOS: {:.4f}%, OS: {:.4f}%, UNK: {:.4f}%'.format(
            epoch, args.nepoch, end_time - start_time, acc_src, acc_labeled_tar, hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

    acc_src_list.append(acc_src)
    acc_labeled_tar_list.append(acc_labeled_tar)
    hos_unlabeled_tar_list.append((hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

    val_score = acc_src + acc_labeled_tar
    if best_val_score < val_score:
        best_val_score = val_score
        best_val_score_idx = epoch
        save_model(model, model_dir, 'val', args.setting, args.seed)

    if best_hos < hos_unlabeled_tar:
        best_hos = hos_unlabeled_tar
        best_hos_idx = epoch
        save_model(model, model_dir, 'test', args.setting, args.seed)

# end for max_epoch
# print('Best Test HOS by val at epoch %d: %.4f - %.4f - %.4f' % (best_val_score_idx, *hos_unlabeled_tar_list[best_val_score_idx]))
print('Best Test HOS at epoch %d: %.4f - %.4f- %.4f' % (best_hos_idx, *hos_unlabeled_tar_list[best_hos_idx]))
save_result(hos_unlabeled_tar_list[best_val_score_idx], hos_unlabeled_tar_list[best_hos_idx], score_dir, args.setting, args.seed)

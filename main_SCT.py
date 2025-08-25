import os
os.environ['MKL_NUM_THREADS']='1'
import time
import datetime
import argparse
import warnings
import torch
import torch.optim as optim
import torch.utils.data
import numpy as np
import random
from models.SCT.models_sct import Prototypical
from models.SCT.loss_sct import simpleshot, get_prototype_label_source_2, cal_mean_loss, classification_loss_function, compute_cluster_center, cal_cos_loss
from dataset import OSHeDADataset, NUSDataset, MRTDataset
from utils import get_config, save_model, save_result
import torch.multiprocessing
from pathlib import Path
torch.multiprocessing.set_sharing_strategy('file_system')
warnings.filterwarnings('ignore')


def tst(model, configuration, srctar):
    model.eval()
    if srctar == 'source':
        N = configuration['ns']
        feature, label = torch.from_numpy(src_dataset.data['ft']).float(), torch.from_numpy(src_dataset.data['lb']).long()
    elif srctar == 'labeled_target':
        N = configuration['nl']
        feature, label = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()
    elif srctar == 'unlabeled_target':
        N = configuration['nu']
        feature, label = torch.from_numpy(tgt_u_dataset.data['ft']).float(), torch.from_numpy(tgt_u_dataset.data['lb']).long()
    else:
        raise Exception('Parameter srctar invalid! ')
    feature_s, label_s = torch.from_numpy(src_dataset.data['ft']).float(), torch.from_numpy(src_dataset.data['lb']).long()
    feature_l, label_l = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()

    with torch.no_grad():
        if torch.cuda.is_available():
            feature, label = feature.cuda(), label.cuda()
            feature_s, label_s = feature_s.cuda(), label_s.cuda()
            feature_l, label_l = feature_l.cuda(), label_l.cuda()
        learned_feature = model(input_feature=feature)
        source_learned_feature = model(input_feature=feature_s)
        l_target_learned_feature = model(input_feature=feature_l)

        s_mean = torch.mean(source_learned_feature, dim=0)
        source_learned_feature -= s_mean
        learned_feature -= s_mean

        prototype_output, _, _ = get_prototype_label_source_2(source_learned_features=source_learned_feature,
                                                              u_target_learned_features=learned_feature,
                                                              source_labels=label_s,
                                                              configuration=configuration,
                                                              combine_pred=args.combine_pred,
                                                              epoch=0)
        if srctar in ['source', 'labeled_target']:
            _ , pred = torch.max(prototype_output.data, 1)
            acc = 0.
            for i in range(configuration['class_number']):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                acc += (float(n_correct) / sum(idx) * 100.).item()
            acc /= configuration['class_number']
            return acc
        else:
            logit , pred = torch.max(prototype_output.data, 1)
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


def train(model, optimizer, configuration):
    best_hos = -float('inf')
    best_val_score = -float('inf')
    acc_src_list = []
    acc_labeled_tar_list = []
    hos_unlabeled_tar_list = []

    # training
    for epoch in range(args.nepoch):
        if epoch == args.nepoch_first:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr
        if epoch % 500 == 0:
            print('optimizer.state_dict', optimizer.state_dict()['param_groups'][0]['lr'])
        start_time = time.time()
        model.train()
        optimizer.zero_grad()
        # prepare data

        source_feature, source_label = torch.from_numpy(src_dataset.data['ft']).float(), torch.from_numpy(src_dataset.data['lb']).long()
        l_target_feature, l_target_label = torch.from_numpy(tgt_l_dataset.data['ft']).float(), torch.from_numpy(tgt_l_dataset.data['lb']).long()
        u_target_feature, u_target_label = torch.from_numpy(tgt_u_dataset.data['ft']).float(), torch.from_numpy(tgt_u_dataset.data['lb']).long()

        if torch.cuda.is_available():
            source_feature, source_label = source_feature.cuda(), source_label.cuda()
            l_target_feature, l_target_label = l_target_feature.cuda(), l_target_label.cuda()
            u_target_feature = u_target_feature.cuda()
        # init
        if epoch == 0:
            acc_src = tst(model, configuration, 'source')
            acc_labeled_tar = tst(model, configuration, 'labeled_target')
            hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = tst(model, configuration, 'unlabeled_target')
            model.train()
            end_time = time.time()
            print('ACC -> ', end='')
            print('Epoch: [{}/{}], {:.1f}s, Src acc: {:.4f}%, LTar acc: {:.4f}%, UTar HOS: {:.4f}%, OS: {:.4f}%, UNK: {:.4f}%'.format(
            epoch, args.nepoch, end_time - start_time, acc_src, acc_labeled_tar, hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar))

        source_learned_feature = model(input_feature=source_feature)
        l_target_learned_feature = model(input_feature=l_target_feature)
        u_target_learned_feature = model(input_feature=u_target_feature)
        sub = torch.mean(source_learned_feature, dim=0)

        # simple shot
        source_learned_feature = simpleshot(source_learned_feature, sub)
        l_target_learned_feature = simpleshot(l_target_learned_feature, sub)
        u_target_learned_feature = simpleshot(u_target_learned_feature, sub)

        error_overall = 0.0

        # get pseudo label
        u_target_output, u_target_pseudo_label, u_target_pseudo_label_all = get_prototype_label_source_2(
            source_learned_features=source_learned_feature,
            u_target_learned_features=u_target_learned_feature,
            source_labels=source_label,
            configuration=configuration,
            combine_pred=args.combine_pred,
            epoch=epoch)


        target_learned_feature_all = torch.cat((l_target_learned_feature, u_target_learned_feature), dim=0)
        # target_label_all = torch.cat((l_target_label.cpu(), u_target_label), dim=0)
        target_pseudo_label = torch.cat((l_target_label, u_target_pseudo_label_all))

        # calculate target prototype
        target_refine_pseudo_label = target_pseudo_label
        target_cluster_center = compute_cluster_center(features=target_learned_feature_all,
                                                       labels=target_refine_pseudo_label,
                                                       class_num=configuration['class_number'])

        # calculate source prototype
        source_cluster_center = compute_cluster_center(features=source_learned_feature,
                                                       labels=source_label,
                                                       class_num=configuration['class_number'])

        source_one_center = torch.mean(source_learned_feature, dim=0)
        target_one_center = torch.mean(target_learned_feature_all, dim=0)
        # calculate DPA loss
        if args.mean_loss and epoch >= args.nepoch_first:
            mean_loss, source_one_center, target_one_center = cal_mean_loss(source_learned_feature,
                                                                            target_learned_feature_all)
            error_overall += mean_loss * args.mean_loss
            if epoch % 10 == 0:
                print('Use mean_loss: ', mean_loss.item() * args.mean_loss)

        # calculate source CrossEntropyLoss loss
        if args.combine_pred.find('Euclidean') != -1 or args.combine_pred.find('Cosine') != -1:
            source_output, _, _ = get_prototype_label_source_2(source_learned_features=source_learned_feature,
                                                               u_target_learned_features=source_learned_feature,
                                                               source_labels=source_label,
                                                               configuration=configuration,
                                                               combine_pred=args.combine_pred,
                                                               epoch=epoch)
            classification_loss = classification_loss_function(source_output, source_label, args.ce_temperature)
            error_overall += classification_loss
            if epoch % 10 == 0:
                print('Use source CE loss: ', classification_loss.item())

        # calculate target CrossEntropyLoss loss
        if args.combine_pred.find('Euclidean') != -1 or args.combine_pred.find('Cosine') != -1:
            l_target_output, _, _ = get_prototype_label_source_2(source_learned_features=source_learned_feature,
                                                                 u_target_learned_features=l_target_learned_feature,
                                                                 source_labels=source_label,
                                                                 configuration=configuration,
                                                                 combine_pred=args.combine_pred,
                                                                 epoch=epoch)
            l_classification_loss = classification_loss_function(l_target_output, l_target_label, args.ce_temperature)
            error_overall += l_classification_loss
            if epoch % 10 == 0:
                print('Use l target loss: ', l_classification_loss.item())

        # # calculate DPA loss and SCT loss
        if (args.cos_loss or args.shift_loss) and (epoch >= args.nepoch_first or not pre_lr_str.strip() == '0'):
            shift_loss, cos_loss = cal_cos_loss(source_one_center, target_one_center,
                                                   source_cluster_center, target_cluster_center)
            if args.shift_loss:
                error_overall += shift_loss * args.shift_loss
            if args.cos_loss:
                error_overall += cos_loss * args.cos_loss
            if epoch % 10 == 0 and args.cos_loss:
                print('Use cos_loss:', cos_loss.item() * args.cos_loss)
            if epoch % 10 == 0 and args.shift_loss:
                print('Use shift_loss:', shift_loss.item() * args.shift_loss)

        # backward propagation
        error_overall.backward()
        optimizer.step()

        # tsting Phase
        acc_src = tst(model, configuration, 'source')
        acc_labeled_tar = tst(model, configuration, 'labeled_target')
        hos_unlabeled_tar, os_unlabeled_tar, unk_unlabeled_tar = tst(model, configuration, 'unlabeled_target')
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
    print('Best Test HOS at epoch %d: %.4f - %.4f- %.4f' % (best_hos_idx, *hos_unlabeled_tar_list[best_hos_idx]))
    save_result(hos_unlabeled_tar_list[best_val_score_idx], hos_unlabeled_tar_list[best_hos_idx], score_dir, args.setting, args.seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--setting', type=str)
    args = parser.parse_args()

    args.nepoch = 1000
    args.nepoch_first = 1000
    args.layer = 'double'
    args.d_common = 256
    args.optimizer = 'Adam'
    args.lr = 0.001
    args.lr_first = 0.01
    args.kd_loss = 1.0
    args.ce_temperature = 1.0
    args.kl_loss = 0.0
    args.cluster_loss = 0.0
    args.mean_loss = 1.0
    args.angle_loss = 1.0
    # args.shift_loss = 1.0
    # args.cos_loss = 1.0
    args.shift_loss = 0.05
    args.cos_loss = 0.1
    args.git_loss = 1.0
    args.git_loss_u = 0
    args.margin_loss = 0
    args.combine_pred = 'Cosine_threshold'
    args.cos_threshold = 0
    args.cluster_method = 'kernel_kmeans'
    args.cluster_iter = 5
    pre_lr_str = '0'

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.gpu != 'osc':
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_dir = 'saved_model/SCT'
    score_dir = 'output/SCT'
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(score_dir).mkdir(parents=True, exist_ok=True)

    config = get_config()[args.setting]
    # config['unk_idx'] = 10
    # config['n_labels'] = 11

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
                    'class_number': config['unk_idx'], 'labeled_amount': len(tgt_l_dataset.data['lb']) // config['unk_idx'], 
                    'd_source': src_dataset.data['ft'].shape[1], 'd_target': tgt_l_dataset.data['ft'].shape[1], 'lamda': config['lamda']}

    model = Prototypical(configuration['d_source'], configuration['d_target'], args.d_common,
                         configuration['class_number'], args.layer)
    if torch.cuda.is_available():
        model = model.cuda()
    if args.optimizer == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=args.lr)
    elif args.optimizer == 'mSGD':
        optimizer = optim.SGD(model.parameters(), lr=args.lr_first, momentum=0.9,
                              weight_decay=0.001, nesterov=True)
    elif args.optimizer == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))

    train(model, optimizer, configuration)
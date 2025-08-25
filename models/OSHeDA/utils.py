import torch
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict


def get_pseudo_data(logits, label, learn_feature, feature, configuration, threshold=0., threshold_unknown=0.5):
    softmax = F.softmax(logits, dim=1)
    pred = torch.argmax(softmax[:, :-1], dim=1)
    # threshold = 1.5/configuration['class_number']
    idx = torch.max(softmax[:, :-1], dim=1)[0] > threshold
    idx = torch.nonzero(idx).squeeze(-1)
    logit_max , _ = torch.max(logits[:, :-1], 1)
    _, indices = torch.sort(logit_max, 0)
    idx_unknown = indices[:(int(len(indices) * threshold_unknown))]
    pred[idx_unknown] = configuration['class_number'] - 1
    idx = torch.unique(torch.cat((idx, idx_unknown)))

    idx_known = (pred[idx] != (configuration['class_number'] - 1))
    n_known = idx_known.sum().item()
    acc_known = (pred[idx][idx_known] == label[idx][idx_known]).sum().item()
    idx_unknown = (pred[idx] == (configuration['class_number'] - 1))
    n_unknown = idx_unknown.sum().item()
    acc_unknown = (pred[idx][idx_unknown] == label[idx][idx_unknown]).sum().item()
    print('Acc Pseudo Known Label: [{}/{}]'.format(acc_known, n_known))
    print('Acc Pseudo Unknown Label: [{}/{}]'.format(acc_unknown, n_unknown))
    return pred[idx], learn_feature[idx], feature[idx], idx


def test_warmup(model, configuration, srctar, feature, label, use_unk_logit=False):
    model.eval()
    with torch.no_grad():
        classifier_output, _ = model(input_feature=feature)
        if srctar in ['source', 'labeled_target']:
            _ , pred = torch.max(classifier_output, 1)
            acc = 0.
            for i in range(configuration['class_number']-1):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                acc += (float(n_correct) / sum(idx) * 100.)
            acc /= (configuration['class_number']-1)
            return acc
        else:
            logit , pred = torch.max(classifier_output, 1)

            if use_unk_logit:
                _, indices = torch.sort(logit, 0)
                idx = int(len(indices) * configuration['lamda'])
                indices = indices[:idx]
                pred[indices] = (configuration['class_number']-1)

            os = 0.
            for i in range(configuration['class_number']-1):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                os += (float(n_correct) / sum(idx) * 100.).item()
            os /= configuration['class_number']-1
            idx = (label == (configuration['class_number']-1))
            n_correct = (pred[idx] == label[idx]).sum().item()
            unk = (float(n_correct) / sum(idx) * 100.).item()
            hos = 2 * os * unk / (os + unk)
            return hos, os, unk


def test(model, configuration, srctar, feature, label):
    model.eval()
    with torch.no_grad():
        classifier_output, _ = model(input_feature=feature)
        if srctar in ['source', 'labeled_target']:
            _ , pred = torch.max(classifier_output, 1)
            acc = 0.
            for i in range(configuration['class_number']-1):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                acc += (float(n_correct) / sum(idx) * 100.)
            acc /= (configuration['class_number']-1)
            return acc
        else:
            logit , pred = torch.max(classifier_output, 1)

            # _, indices = torch.sort(logit, 0)
            # idx = int(len(indices) * configuration['lamda'])
            # indices = indices[:idx]
            # pred[indices] = (configuration['class_number']-1)

            os = 0.
            for i in range(configuration['class_number']-1):
                idx = (label == i)
                n_correct = (pred[idx] == label[idx]).sum().item()
                os += (float(n_correct) / sum(idx) * 100.).item()
            os /= configuration['class_number']-1
            idx = (label == (configuration['class_number']-1))
            n_correct = (pred[idx] == label[idx]).sum().item()
            unk = (float(n_correct) / sum(idx) * 100.).item()
            hos = 2 * os * unk / (os + unk)
            return hos, os, unk
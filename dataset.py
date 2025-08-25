import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import pandas as pd
import numpy as np
import os
import pickle as pkl
import scipy.io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize



class OSHeDADataset(Dataset):
    def __init__(self, hparams, data_split, seed, transform=None):
        self.hparams = hparams
        self.data_split = data_split
        if data_split == 'src':
            data = scipy.io.loadmat(self.hparams['src_dir'])
        elif data_split in ['tgt_l', 'tgt_u']:
            data = scipy.io.loadmat(self.hparams['tgt_dir'])
        if self.data_split == 'src':
            data['source_labels'][0][seed] = data['source_labels'][0][seed] - 1
            sel_idx = np.where(data['source_labels'][0][seed] < self.hparams['unk_idx'])
            self.data = {'ft': data['source_features'][0][seed][sel_idx[0]], 'lb': data['source_labels'][0][seed][sel_idx]}
        elif self.data_split == 'tgt_l':
            data['training_labels'][0][seed] = data['training_labels'][0][seed] - 1
            sel_idx = np.where(data['training_labels'][0][seed] < self.hparams['unk_idx'])
            self.data = {'ft': data['training_features'][0][seed][sel_idx[0]], 'lb': data['training_labels'][0][seed][sel_idx]}
        elif self.data_split == 'tgt_u':
            data['testing_labels'][0][seed] = data['testing_labels'][0][seed] - 1
            self.data = {'ft': data['testing_features'][0][seed], 
                         'lb': np.where(data['testing_labels'][0][seed][:, 0] < self.hparams['unk_idx'], 
                                        data['testing_labels'][0][seed][:, 0], self.hparams['unk_idx'])}
        if transform is not None:
            assert transform in ['l2', 'l1', 'max']
            self.data['ft'] = normalize(self.data['ft'], norm=transform, axis=1)

        
    def __len__(self):
        return len(self.data['lb'])
    
    def __getitem__(self, idx):
        ft = self.data['ft'][idx]
        lb = self.data['lb'][idx]
        return ft, lb


class MRTDataset(Dataset):
    def __init__(self, hparams, data_split, seed, transform=None):
        self.hparams = hparams
        self.data_split = data_split
        if data_split == 'src':
            data = scipy.io.loadmat(self.hparams['src_dir'])
        elif data_split in ['tgt_l', 'tgt_u']:
            data = scipy.io.loadmat(self.hparams['tgt_dir'])
        data['labels'] = data['labels'] - 1
        idx_train, idx_test = train_test_split(np.arange(505), train_size=20, random_state=seed)
        print(len(idx_train), len(idx_test))
        if self.data_split == 'src':
            sel_idx = np.where(data['labels'] < self.hparams['unk_idx'])
            self.data = {'ft': data['features'][sel_idx[0]], 'lb': data['labels'][sel_idx]}
        elif self.data_split == 'tgt_l':
            sel_idx = np.where(data['labels'] < self.hparams['unk_idx'])
            ft = data['features'][sel_idx[0]]
            lb = data['labels'][sel_idx]
            ft_filtered = []
            lb_filtered = []
            for i in range(self.hparams['unk_idx']):
                idx = np.where(lb == i)
                ft_filtered.append(ft[idx][idx_train])
                lb_filtered.append(lb[idx][idx_train])
            self.data = {'ft': np.concatenate(ft_filtered, axis=0), 'lb': np.concatenate(lb_filtered, axis=0)}
        elif self.data_split == 'tgt_u':
            ft = data['features']
            lb = data['labels'][:, 0]
            ft_filtered = []
            lb_filtered = []
            for i in range(6):
                idx = np.where(lb == i)
                ft_filtered.append(ft[idx][idx_test])
                lb_filtered.append(lb[idx][idx_test])
            ft = np.concatenate(ft_filtered, axis=0)
            lb = np.concatenate(lb_filtered, axis=0)
            self.data = {'ft': ft, 
                         'lb': np.where(lb < self.hparams['unk_idx'], 
                                        lb, self.hparams['unk_idx'])}
        if transform is not None:
            assert transform in ['l2', 'l1', 'max']
            self.data['ft'] = normalize(self.data['ft'], norm=transform, axis=1)

        
    def __len__(self):
        return len(self.data['lb'])
    
    def __getitem__(self, idx):
        ft = self.data['ft'][idx]
        lb = self.data['lb'][idx]
        return ft, lb


class NUSDataset(Dataset):
    def __init__(self, hparams, data_split, seed, transform=None):
        self.hparams = hparams
        self.data_split = data_split
        if data_split == 'src':
            data = scipy.io.loadmat(self.hparams['src_dir'])
        elif data_split in ['tgt_l', 'tgt_u']:
            data = scipy.io.loadmat(self.hparams['tgt_dir'])
        data['labels'] = data['labels'] - 1
        idx_train, idx_test = train_test_split(np.arange(103), train_size=3, random_state=seed)
        if self.data_split == 'src':
            sel_idx = np.where(data['labels'] < self.hparams['unk_idx'])
            self.data = {'ft': data['features'][sel_idx[0]], 'lb': data['labels'][sel_idx]}
        elif self.data_split == 'tgt_l':
            sel_idx = np.where(data['labels'] < self.hparams['unk_idx'])
            ft = data['features'][sel_idx[0]]
            lb = data['labels'][sel_idx]
            ft_filtered = []
            lb_filtered = []
            for i in range(self.hparams['unk_idx']):
                idx = np.where(lb == i)
                ft_filtered.append(ft[idx][idx_train])
                lb_filtered.append(lb[idx][idx_train])
            self.data = {'ft': np.concatenate(ft_filtered, axis=0), 'lb': np.concatenate(lb_filtered, axis=0)}
        elif self.data_split == 'tgt_u':
            ft = data['features']
            lb = data['labels'][:, 0]
            ft_filtered = []
            lb_filtered = []
            for i in range(8):
                idx = np.where(lb == i)
                ft_filtered.append(ft[idx][idx_test])
                lb_filtered.append(lb[idx][idx_test])
            ft = np.concatenate(ft_filtered, axis=0)
            lb = np.concatenate(lb_filtered, axis=0)
            self.data = {'ft': ft, 
                         'lb': np.where(lb < self.hparams['unk_idx'], 
                                        lb, self.hparams['unk_idx'])}
        if transform is not None:
            assert transform in ['l2', 'l1', 'max']
            self.data['ft'] = normalize(self.data['ft'], norm=transform, axis=1)

        
    def __len__(self):
        return len(self.data['lb'])
    
    def __getitem__(self, idx):
        ft = self.data['ft'][idx]
        lb = self.data['lb'][idx]
        return ft, lb

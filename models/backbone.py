import torch
import torch.nn as nn
import torchvision
from models.resnet1D import resnet18, resnet34, resnet50

class FeatureExtractorResNet(nn.Module):
    def __init__(self, feature_dim, n_channel):
        super(FeatureExtractorResNet, self).__init__()
        self.feature_dim = feature_dim
        self.n_channel = n_channel
        self.network = nn.Sequential(torchvision.models.resnet18(pretrained=True), nn.Linear(512, feature_dim))

        if n_channel != 3:
            self.network.conv1 = nn.Conv2d(n_channel, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)

        # save memory
        del self.network[0].fc
        self.network[0].fc = nn.Identity()
        # self.freeze_bn()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(self.network(x))
    
class FeatureExtractorResNet1D(nn.Module):
    def __init__(self, feature_dim, n_channel):
        super(FeatureExtractorResNet1D, self).__init__()
        self.feature_dim = feature_dim
        self.n_channel = n_channel
        self.network = nn.ModuleList([resnet18(num_classes=feature_dim) for _ in range(n_channel)])
    
    def forward(self, x):
        out = []
        for i in range(self.n_channel):
            out.append(self.network[i](x[:, :, i].unsqueeze(1)))
        out = torch.cat(out, dim=1)
        return out
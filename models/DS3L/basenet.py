from torchvision import models
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Function
from models.DS3L.wideresnet import MetaModule, MetaLinear
from models.backbone import FeatureExtractorResNet

# HDA Feature Projector
class Projector(MetaModule):
    def __init__(self, d_input, d_common, layer):
        super(Projector, self).__init__()
        if layer.lower() == "single":
            layer = MetaLinear(d_input, d_common)
            leaky_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

            # init weight and bias
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.normal_(layer.bias, std=0.01)

            projector = nn.Sequential(layer, leaky_relu)
        elif layer.lower() == "double":
            d_intermediate = int((d_input + d_common) / 2)
            layer1 = MetaLinear(d_input, d_intermediate)
            leaky_relu1 = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            layer2 = MetaLinear(d_intermediate, d_common)
            leaky_relu2 = nn.LeakyReLU(negative_slope=0.2, inplace=True)

            # init weight and bias
            nn.init.normal_(layer1.weight, std=0.01)
            nn.init.normal_(layer1.bias, std=0.01)
            nn.init.normal_(layer2.weight, std=0.01)
            nn.init.normal_(layer2.bias, std=0.01)

            projector = nn.Sequential(layer1, leaky_relu1, layer2, leaky_relu2)
        else:
            raise Exception("Input layer invalid! ")
        self.projector = projector

    def forward(self, x):
        return nn.functional.normalize(self.projector(x), dim=1, p=2)


# Label Classifier
class Classifier(MetaModule):
    def __init__(self, d_common, class_number):
        super(Classifier, self).__init__()
        layer = MetaLinear(d_common, class_number)
        leakey_relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # init weight and bias
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.normal_(layer.bias, std=0.01)

        self.class_classifier = nn.Sequential(layer, leakey_relu)

    def forward(self, x):
        return self.class_classifier(x)
    
# Prototypical Network
class Prototypical(MetaModule):
    def __init__(self, d_input, d_output, class_number, layer, encoder=False):
        super(Prototypical, self).__init__()
        self.d_output = d_output
        self.d_input = d_input
        self.class_number = class_number
        self.layer = layer
        self.encoder = encoder
        self.projector = Projector(self.d_input, self.d_output, self.layer)
        self.classifier = Classifier(self.d_output, self.class_number)
        if encoder:
            self.encoder = FeatureExtractorResNet(self.d_input, 3)

    def forward(self, x):
        if self.encoder:
            input_feature = self.encoder(x)
        else:
            input_feature = x
        feature = self.projector(input_feature)
        feature = feature.view(-1, self.d_output)
        classifier_output = self.classifier(feature)
        return classifier_output, feature
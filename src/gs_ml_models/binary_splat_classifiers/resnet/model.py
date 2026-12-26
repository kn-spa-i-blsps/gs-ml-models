"""ImageNet-pretrained ResNets for image quality scoring."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

from gs_ml_models import TORCH_DEVICE
from gs_ml_models.binary_splat_classifiers.simple_cnn.model import SimpleCNNClassifier


class QualityResNet(nn.Module):
    def __init__(self, pretrained=True, image_size=(384, 512), architecture='resnet18'):
        super().__init__()
        self.image_size = tuple(image_size)
        if architecture == 'resnet18':
            self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        elif architecture == 'resnet50':
            self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        else:
            raise ValueError(f'Unsupported ResNet architecture: {architecture}')
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=self.image_size, mode='bilinear', align_corners=False, antialias=True)
        return torch.sigmoid(self.backbone((x - self.mean) / self.std)).squeeze(-1)


class ResNetBinaryClassifier(SimpleCNNClassifier):
    """Binary scorer sharing the fair-loader and validation training API."""

    architecture = 'resnet18'

    def __init__(self, lr=1e-4, epochs=20, batch_size=8, device=TORCH_DEVICE,
                 image_size=(384, 512), pretrained=True, weight_decay=1e-4):
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.device = device
        self.image_size = tuple(image_size)
        self.pretrained = pretrained
        self.weight_decay = weight_decay
        self._reset()

    def _reset(self):
        self.net = QualityResNet(self.pretrained, self.image_size, self.architecture).to(self.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def save(self, filename):
        torch.save({'config': {'lr': self.lr, 'epochs': self.epochs, 'batch_size': self.batch_size,
                               'image_size': list(self.image_size), 'weight_decay': self.weight_decay},
                    'state_dict': self.net.state_dict()}, filename)

    @classmethod
    def load(cls, filename, device=TORCH_DEVICE):
        checkpoint = torch.load(filename, map_location=device, weights_only=True)
        model = cls(**checkpoint['config'], device=device, pretrained=False)
        model.net.load_state_dict(checkpoint['state_dict'])
        return model


class ResNet50BinaryClassifier(ResNetBinaryClassifier):
    """ResNet-50 variant with the same binary classifier interface."""

    architecture = 'resnet50'

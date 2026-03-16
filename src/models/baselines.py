import torch
import torch.nn as nn
from torchvision.models import resnet18, wide_resnet50_2

class ResNetBaseline(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNetBaseline, self).__init__()
        # Optimized for CIFAR-10 (32x32)
        self.model = resnet18(weights=None, num_classes=num_classes)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()

    def forward(self, x):
        return self.model(x)

class WideResNetRobust(nn.Module):
    def __init__(self, num_classes=10):
        super(WideResNetRobust, self).__init__()
        # WideResNet is often more robust to noise
        self.model = wide_resnet50_2(weights=None, num_classes=num_classes)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()

    def forward(self, x):
        return self.model(x)

class SimpleViT(nn.Module):
    """
    Vision Transformer (ViT) architecture optimized for 32x32 image resolution.
    
    Uses 4x4 patching and global self-attention to test structural robustness
    against local kernel-based CNN filtering.
    """
    def __init__(self, num_classes=10, patch_size=4, embed_dim=128, num_heads=8, num_layers=4):
        super(SimpleViT, self).__init__()
        self.patch_size = patch_size
        num_patches = (32 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x) # [B, C, H, W]
        x = x.flatten(2).transpose(1, 2) # [B, N, C]
        
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        
        x = self.transformer(x)
        x = x[:, 0] # Take CLS token
        return self.fc(x)

def get_model(name='resnet18', num_classes=10):
    if name == 'resnet18':
        return ResNetBaseline(num_classes=num_classes)
    elif name == 'wideresnet':
        return WideResNetRobust(num_classes=num_classes)
    elif name == 'vit':
        return SimpleViT(num_classes=num_classes)
    else:
        raise ValueError(f"Model {name} not supported")

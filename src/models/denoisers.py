import torch
import torch.nn as nn

class DenoisingAutoencoder(nn.Module):
    """
    A simple Convolutional Denoising Autoencoder.
    """
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, kernel_size=2, stride=2),
            nn.Sigmoid() # Image output in [0, 1]
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class RobustClassifier(nn.Module):
    """
    Combines DAE and a Classifier.
    """
    def __init__(self, denoiser, classifier):
        super(RobustClassifier, self).__init__()
        self.denoiser = denoiser
        self.classifier = classifier
        
        # CIFAR-10 Normalization layers (as constants)
        self.register_buffer('mean', torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1))

    def forward(self, x):
        # 1. Denoise Input (Output is Sigmoid [0, 1])
        denoised = self.denoiser(x)
        
        # 2. Normalize for Classifier (expects mean/std normalized tensors)
        denoised_norm = (denoised - self.mean) / self.std
        
        # 3. Classify
        logits = self.classifier(denoised_norm)
        return logits, denoised

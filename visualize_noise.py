import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from src.data.dataset import NoisyDataset
import os

def visualize_noise_grid():
    """
    Generates a grid of images showing different noise types and severities.
    """
    # Load a few clean images
    clean_base = datasets.CIFAR10(root='./data', train=False, download=True)
    
    noise_types = ['gaussian', 's&p', 'motion', 'low_light', 'speckle']
    severities = [1, 3, 5] # Low, Medium, High
    
    fig, axes = plt.subplots(len(noise_types), len(severities) + 1, figsize=(15, 12))
    plt.suptitle("Impact of Extreme Noise on CIFAR-10 Samples", fontsize=16)

    # Pick a random image index
    idx = np.random.randint(0, 100)
    
    for i, nt in enumerate(noise_types):
        # Clean image in the first column
        clean_img, _ = clean_base[idx]
        if i == 0:
            axes[i, 0].set_title("Original (Clean)")
        axes[i, 0].imshow(clean_img)
        axes[i, 0].axis('off')
        axes[i, 0].set_ylabel(nt.upper(), fontsize=12, fontweight='bold')

        for j, sev in enumerate(severities):
            noisy_ds = NoisyDataset(clean_base, noise_type=nt, severity=sev)
            noisy_img_tensor, _ = noisy_ds[idx]
            
            # Convert tensor back to numpy for display
            # Note: NoisyDataset returns tensor [C, H, W]
            noisy_img = noisy_img_tensor.permute(1, 2, 0).numpy()
            
            # Clip for visualization
            noisy_img = np.clip(noisy_img, 0, 1)
            
            axes[i, j+1].imshow(noisy_img)
            axes[i, j+1].axis('off')
            if i == 0:
                axes[i, j+1].set_title(f"Severity {sev}")

    plt.tight_layout()
    os.makedirs('reports/figures', exist_ok=True)
    plt.savefig('reports/figures/noise_visualization.png')
    print("Visualization saved to reports/figures/noise_visualization.png")
    plt.show()

if __name__ == "__main__":
    visualize_noise_grid()

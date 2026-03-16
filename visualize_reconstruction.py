import torch
import matplotlib.pyplot as plt
import numpy as np
from src.data.dataset import get_dataloader
from src.models.denoisers import DenoisingAutoencoder
import os

def visualize_reconstruction(noise_type='gaussian', severity=3, checkpoint_path=None, use_kaggle=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = DenoisingAutoencoder().to(device)
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print("Warning: No checkpoint found. Visualizing untrained model output.")
    
    model.eval()

    # 2. Get Data (Using return_clean for perfect alignment)
    loader = get_dataloader(name='cifar10', train=False, noise_type=noise_type, 
                            severity=severity, batch_size=5, use_kaggle=use_kaggle, 
                            return_clean=True)
    
    noisy_batch, clean_batch, _ = next(iter(loader))
    
    with torch.no_grad():
        reconstructed_batch = model(noisy_batch.to(device)).cpu()

    # 3. Plotting
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    plt.suptitle(f"DAE Reconstruction: {noise_type} (Severity {severity})", fontsize=16)

    # CIFAR-10 Normalization stats
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])

    for i in range(5):
        # Original (Clean)
        # return_clean returns raw tensors, we might need to handle normalization if it was applied
        clean_img = clean_batch[i].permute(1, 2, 0).numpy()
        axes[0, i].imshow(np.clip(clean_img, 0, 1))
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')

        # Noisy Input
        noisy_img = noisy_batch[i].permute(1, 2, 0).numpy()
        noisy_img = noisy_img * std + mean
        axes[1, i].imshow(np.clip(noisy_img, 0, 1))
        axes[1, i].set_title("Noisy Input")
        axes[1, i].axis('off')

        # Reconstructed
        recon_img = reconstructed_batch[i].permute(1, 2, 0).numpy()
        # DAE output is Sigmoid [0, 1]
        axes[2, i].imshow(np.clip(recon_img, 0, 1))
        axes[2, i].set_title("Reconstructed")
        axes[2, i].axis('off')

    plt.tight_layout()
    os.makedirs('reports/figures', exist_ok=True)
    plt.savefig('reports/figures/reconstruction_comparison.png')
    print("Reconstruction comparison saved to reports/figures/reconstruction_comparison.png")
    plt.show()

if __name__ == "__main__":
    # Check for latest 5th epoch checkpoint
    ckpt = 'checkpoints/dae_gaussian_sev3_epoch5.pth'
    visualize_reconstruction(checkpoint_path=ckpt, use_kaggle=False) # Kaggle doesn't easily support return_clean yet

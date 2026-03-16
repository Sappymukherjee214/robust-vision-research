import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data.dataset import get_dataloader
from src.models.denoisers import DenoisingAutoencoder
import os
from tqdm import tqdm

def run_reconstruction_ablation(checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = DenoisingAutoencoder().to(device)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Analyzing robust performance with {checkpoint_path}")
    else:
        print(f"Error: Checkpoint {checkpoint_path} not found. Run training first.")
        return

    model.eval()
    criterion = nn.MSELoss()

    noise_types = ['gaussian', 's&p', 'motion', 'low_light', 'speckle']
    severities = [1, 2, 3, 4, 5]
    
    results = []

    for nt in noise_types:
        for sev in severities:
            print(f"Evaluating {nt} Severity {sev}...")
            
            # Get dirty and clean pairs
            noisy_loader = get_dataloader(name='cifar10', train=False, noise_type=nt, severity=sev, batch_size=64)
            clean_loader = get_dataloader(name='cifar10', train=False, noise_type=None, batch_size=64)
            
            total_mse = 0
            count = 0
            
            # We only evaluate a subset for speed in ablation
            max_batches = 10 
            
            with torch.no_grad():
                for i, ((noisy_imgs, _), (clean_imgs, _)) in enumerate(zip(noisy_loader, clean_loader)):
                    if i >= max_batches: break
                    
                    noisy_imgs, clean_imgs = noisy_imgs.to(device), clean_imgs.to(device)
                    reconstructed = model(noisy_imgs)
                    
                    # MSE between reconstruction and original clean image
                    loss = criterion(reconstructed, clean_imgs)
                    total_mse += loss.item()
                    count += 1
            
            avg_mse = total_mse / count
            results.append({
                'noise_type': nt,
                'severity': sev,
                'mse': avg_mse
            })

    # 3. Process and Plot
    df = pd.DataFrame(results)
    os.makedirs('reports', exist_ok=True)
    df.to_csv('reports/ablation_mse_results.csv', index=False)

    plt.figure(figsize=(10, 6))
    for nt in noise_types:
        subset = df[df['noise_type'] == nt]
        plt.plot(subset['severity'], subset['mse'], marker='o', label=nt)

    plt.title("Ablation Study: Reconstruction Error vs Noise Severity")
    plt.xlabel("Noise Severity Level")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    os.makedirs('reports/figures', exist_ok=True)
    plt.savefig('reports/figures/ablation_mse_plot.png')
    print("Ablation study complete. Results saved in reports/.")
    plt.show()

if __name__ == "__main__":
    ckpt = 'checkpoints/dae_gaussian_sev3_epoch5.pth'
    run_reconstruction_ablation(ckpt)

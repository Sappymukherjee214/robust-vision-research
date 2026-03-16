import torch
import torch.nn as nn
import torch.optim as optim
from src.data.dataset import get_dataloader
from src.models.denoisers import DenoisingAutoencoder
from tqdm import tqdm
import os

def train_denoiser(noise_type='gaussian', severity=3, epochs=20, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DAE for {noise_type} (Severity {severity}) on {device}")

    # 1. Dataset - We now use return_clean=True to get pairs in one loader
    loader = get_dataloader(name='cifar10', train=True, noise_type=noise_type, 
                            severity=severity, batch_size=128, return_clean=True)
    
    dae = DenoisingAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(dae.parameters(), lr=lr)

    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(1, epochs + 1):
        dae.train()
        total_loss = 0
        
        # New loop structure with single loader
        for noisy_imgs, clean_imgs, _ in tqdm(loader, desc=f"Epoch {epoch}"):
            noisy_imgs, clean_imgs = noisy_imgs.to(device), clean_imgs.to(device)
            
            optimizer.zero_grad()
            reconstructed = dae(noisy_imgs)
            loss = criterion(reconstructed, clean_imgs)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}/{epochs} - Loss: {avg_loss:.6f}")
        
        if epoch % 5 == 0:
            torch.save(dae.state_dict(), f'checkpoints/dae_{noise_type}_sev{severity}_epoch{epoch}.pth')

    print("DAE Training Complete.")
    return dae

if __name__ == "__main__":
    # Example: Training for Gaussian Noise
    train_denoiser(noise_type='gaussian', severity=3, epochs=5) # Short run for demo

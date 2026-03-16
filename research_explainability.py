import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from src.models.baselines import get_model
from src.models.denoisers import DenoisingAutoencoder, RobustClassifier
from src.data.dataset import get_dataloader
from torchvision import datasets, transforms
from visualize_gradcam import GradCAM

def compare_explainability(noise_type='gaussian', severity=4, dae_checkpoint='checkpoints/dae_gaussian_sev3_epoch5.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Models
    baseline = get_model('resnet18').to(device)
    baseline.eval()
    
    dae = DenoisingAutoencoder()
    if os.path.exists(dae_checkpoint):
        dae.load_state_dict(torch.load(dae_checkpoint, map_location=device))
    
    robust_model = RobustClassifier(dae, baseline).to(device)
    robust_model.eval()
    
    # Target layers for Grad-CAM
    target_layer_base = baseline.model.layer4[-1].conv2
    target_layer_robust = robust_model.classifier.model.layer4[-1].conv2
    
    cam_base = GradCAM(baseline, target_layer_base)
    cam_robust = GradCAM(robust_model.classifier, target_layer_robust)
    
    # 2. Get Data
    clean_ds = datasets.CIFAR10(root='./data', train=False, download=True)
    loader = get_dataloader(name='cifar10', train=False, noise_type=noise_type, 
                            severity=severity, batch_size=1, use_kaggle=True)
    
    idx = np.random.randint(0, 50)
    clean_img_pil, label = clean_ds[idx]
    noisy_tensor, _ = next(iter(loader))
    
    # Preprocess
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    clean_tensor = transform(clean_img_pil).unsqueeze(0).to(device)
    noisy_tensor = noisy_tensor.to(device)
    
    # Denoise for visualization
    with torch.no_grad():
        denoised_tensor = dae(noisy_tensor)
        denoised_norm = (denoised_tensor - robust_model.mean) / robust_model.std

    # 3. Generate Heatmaps
    heatmap_base = cam_base.generate_cam(noisy_tensor, target_class=label)
    heatmap_robust = cam_robust.generate_cam(denoised_norm, target_class=label)
    
    # 4. Plotting
    os.makedirs('reports/figures', exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Unnormalize noisy for display
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    noisy_disp = (noisy_tensor.squeeze(0).cpu() * std + mean).permute(1, 2, 0).numpy()
    denoised_disp = denoised_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
    
    # Subplot 1: Baseline on Noisy
    axes[0].imshow(np.clip(noisy_disp, 0, 1))
    axes[0].imshow(heatmap_base, cmap='jet', alpha=0.5)
    axes[0].set_title(f"Baseline on Noisy\n(Targets Corrupted Features)")
    axes[0].axis('off')
    
    # Subplot 2: Denoised result
    axes[1].imshow(np.clip(denoised_disp, 0, 1))
    axes[1].set_title(f"DAE Restored Image\n(Noise Removed)")
    axes[1].axis('off')
    
    # Subplot 3: Robust Model on Denoised
    axes[2].imshow(np.clip(denoised_disp, 0, 1))
    axes[2].imshow(heatmap_robust, cmap='jet', alpha=0.5)
    axes[2].set_title(f"Robust Model\n(Targets Structural Features)")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('reports/figures/explainability_comparison.png')
    print("Research visualization saved to reports/figures/explainability_comparison.png")
    plt.show()

if __name__ == "__main__":
    compare_explainability()

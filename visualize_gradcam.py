import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from src.models.baselines import get_model
from src.data.dataset import NoisyDataset
from torchvision import datasets, transforms
import PIL.Image as Image

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_image, target_class=None):
        model_output = self.model(input_image)
        
        if target_class is None:
            target_class = model_output.argmax(dim=1).item()
            
        self.model.zero_grad()
        model_output[:, target_class].backward()
        
        gradients = self.gradients.detach().cpu().numpy()[0]
        activations = self.activations.detach().cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (32, 32))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        return cam

from src.data.dataset import get_dataloader

def visualize_gradcam_comparison(noise_type='gaussian', severity=5, model_name='resnet18', use_kaggle=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(model_name).to(device)
    model.eval()
    
    # Target layer for Grad-CAM
    if model_name == 'resnet18' or model_name == 'wideresnet':
        target_layer = model.model.layer4[-1].conv2
    else:
        print(f"Grad-CAM not straightforward for {model_name}, skipping.")
        return

    cam_gen = GradCAM(model, target_layer)
    
    # Load clean image
    clean_ds = datasets.CIFAR10(root='./data', train=False, download=True)
    
    # Load noisy image using our pipeline
    loader = get_dataloader(name='cifar10', train=False, noise_type=noise_type, 
                            severity=severity, batch_size=1, use_kaggle=use_kaggle)
    
    # Get a specific example
    idx = np.random.randint(0, 100)
    clean_img_pil, label = clean_ds[idx]
    
    # Find the corresponding noisy image in the loader if possible, or just take first from loader for simplicity
    noisy_tensor, _ = next(iter(loader))
    
    # Preprocess clean for model
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    clean_tensor = transform(clean_img_pil).unsqueeze(0).to(device)
    noisy_tensor = noisy_tensor.to(device)
    
    # Generate CAMs
    cam_clean = cam_gen.generate_cam(clean_tensor, target_class=label)
    cam_noisy = cam_gen.generate_cam(noisy_tensor, target_class=label)
    
    # Plotting
    os.makedirs('reports/figures', exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # Clean
    axes[0, 0].imshow(clean_img_pil)
    axes[0, 0].set_title(f"Clean Image (Class {label})")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(clean_img_pil)
    axes[0, 1].imshow(cam_clean, cmap='jet', alpha=0.5)
    axes[0, 1].set_title("Grad-CAM (Clean)")
    axes[0, 1].axis('off')
    
    # Noisy
    # Need to unnormalize for visualization
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    noisy_img_unnorm = noisy_tensor.squeeze(0).cpu() * std + mean
    noisy_img_np = noisy_img_unnorm.permute(1, 2, 0).numpy()
    noisy_img_np = np.clip(noisy_img_np, 0, 1)
    
    axes[1, 0].imshow(noisy_img_np)
    axes[1, 0].set_title(f"Noisy ({noise_type} S{severity})")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(noisy_img_np)
    axes[1, 1].imshow(cam_noisy, cmap='jet', alpha=0.5)
    axes[1, 1].set_title("Grad-CAM (Noisy)")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('reports/figures/gradcam_comparison.png')
    print("Grad-CAM comparison saved to reports/figures/gradcam_comparison.png")
    plt.show()

if __name__ == "__main__":
    import os
    visualize_gradcam_comparison(use_kaggle=True)

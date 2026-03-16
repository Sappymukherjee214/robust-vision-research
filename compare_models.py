import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import os
from src.data.dataset import get_dataloader
from src.models.baselines import get_model
from src.models.denoisers import DenoisingAutoencoder, RobustClassifier
from src.utils.trainer import evaluate

def run_comparison_benchmark(noise_types=['gaussian'], severities=[1, 2, 3, 4, 5], dae_checkpoint=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Comparison Benchmark on {device}...")

    # 1. Initialize Baseline Model
    baseline = get_model('resnet18').to(device)
    baseline.eval()

    # 2. Initialize Robust Model (DAE + Baseline)
    dae = DenoisingAutoencoder()
    if dae_checkpoint and os.path.exists(dae_checkpoint):
        dae.load_state_dict(torch.load(dae_checkpoint, map_location=device))
        print(f"Loaded DAE from {dae_checkpoint}")
    else:
        print("Warning: No DAE checkpoint found. Results will be for untrained DAE.")
    
    robust_model = RobustClassifier(dae, baseline).to(device)
    robust_model.eval()

    results = []

    for nt in noise_types:
        for sev in severities:
            print(f"Testing Noise: {nt} | Severity: {sev}")
            # Use Kaggle source for standard benchmark
            test_loader = get_dataloader(
                name='cifar10', 
                train=False, 
                noise_type=nt, 
                severity=sev, 
                batch_size=128,
                use_kaggle=True
            )

            # Evaluate Baseline
            base_acc = evaluate(baseline, test_loader, device)
            
            # Evaluate Robust (DAE + Baseline)
            # The trainer's evaluate() function already handles the (logits, denoised) tuple
            robust_acc = evaluate(robust_model, test_loader, device)

            print(f" -> Baseline: {base_acc:.2f}% | Robust: {robust_acc:.2f}%")
            
            results.append({
                'noise_type': nt,
                'severity': sev,
                'baseline_acc': base_acc,
                'robust_acc': robust_acc
            })

    # 3. Save and Plot
    df = pd.DataFrame(results)
    os.makedirs('reports', exist_ok=True)
    df.to_csv('reports/comparison_results.csv', index=False)
    
    plot_results(df)

def plot_results(df):
    os.makedirs('reports/figures', exist_ok=True)
    noise_types = df['noise_type'].unique()
    
    for nt in noise_types:
        subset = df[df['noise_type'] == nt]
        plt.figure(figsize=(10, 6))
        plt.plot(subset['severity'], subset['baseline_acc'], marker='o', label='Baseline (ResNet-18)', color='red', linestyle='dashed')
        plt.plot(subset['severity'], subset['robust_acc'], marker='s', label='Robust (DAE + ResNet-18)', color='blue')
        
        plt.title(f"Robustness Comparison: {nt.capitalize()} Noise", fontsize=14)
        plt.xlabel("Noise Severity", fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.savefig(f'reports/figures/robustness_curve_{nt}.png')
        print(f"Plot saved to reports/figures/robustness_curve_{nt}.png")
        plt.close()

if __name__ == "__main__":
    ckpt = 'checkpoints/dae_gaussian_sev3_epoch5.pth'
    run_comparison_benchmark(dae_checkpoint=ckpt)

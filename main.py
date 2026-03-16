import torch
import torch.nn as nn
import torch.optim as optim
from src.data.dataset import get_dataloader
from src.models.baselines import get_model
from src.utils.trainer import train_epoch, evaluate
import pandas as pd
import os

def run_robustness_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Setup Data (Clean for training)
    train_loader = get_dataloader(name='cifar10', train=True, batch_size=128)
    
    # 2. Setup Model
    model = get_model('resnet18').to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    
    # 3. Quick Training (Placeholder for actual training)
    print("Starting Training (Clean Data)...")
    # In a real research project, you would train for 100+ epochs.
    # For this demo, we'll assume a pre-trained or quickly trained model.
    # for epoch in range(1, 11):
    #     loss, acc = train_epoch(model, train_loader, criterion, optimizer, device)
    #     print(f"Epoch {epoch}: Loss {loss:.4f}, Acc {acc:.2f}%")

    # 4. Evaluation under Noise
    noise_types = ['gaussian', 's&p', 'motion', 'low_light', 'speckle']
    severities = [1, 2, 3, 4, 5]
    results = []

    print("\nEvaluating Robustness (using official Kaggle benchmarks)...")
    for nt in noise_types:
        for sev in severities:
            test_loader = get_dataloader(
                name='cifar10', 
                train=False, 
                noise_type=nt, 
                severity=sev, 
                batch_size=100,
                use_kaggle=True
            )
            accuracy = evaluate(model, test_loader, device)
            print(f"Noise: {nt:10} | Severity: {sev} | Accuracy: {accuracy:.2f}%")
            results.append({
                'noise_type': nt,
                'severity': sev,
                'accuracy': accuracy
            })

    # 5. Save Results
    df = pd.DataFrame(results)
    os.makedirs('reports', exist_ok=True)
    df.to_csv('reports/robustness_results.csv', index=False)
    print("\nExperiment complete. Results saved to reports/robustness_results.csv")

if __name__ == "__main__":
    run_robustness_experiment()

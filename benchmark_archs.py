import torch
import pandas as pd
import os
from src.data.dataset import get_dataloader
from src.models.baselines import get_model
from src.utils.trainer import evaluate

def benchmark_architectures(noise_type='gaussian', severity=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_to_test = ['resnet18', 'wideresnet', 'vit']
    
    loader = get_dataloader(name='cifar10', train=False, noise_type=noise_type, 
                            severity=severity, batch_size=128, use_kaggle=True)
    
    results = []
    
    for m_name in models_to_test:
        print(f"Benchmarking Architecture: {m_name}...")
        try:
            model = get_model(m_name).to(device)
            acc = evaluate(model, loader, device)
            print(f" -> {m_name} Accuracy: {acc:.2f}%")
            results.append({'architecture': m_name, 'accuracy': acc})
        except Exception as e:
            print(f"Failed to test {m_name}: {e}")

    df = pd.DataFrame(results)
    os.makedirs('reports', exist_ok=True)
    df.to_csv('reports/architecture_benchmark.csv', index=False)
    print("\nArchitecture comparison complete. Saved to reports/architecture_benchmark.csv")

if __name__ == "__main__":
    benchmark_architectures()

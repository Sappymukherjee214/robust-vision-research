# Dataset Strategy & Noise Benchmarking

This research utilizes two distinct modes of data acquisition and corruption: **Synthetic Noise Generation** and **Standardized CIFAR-10-C Benchmarking**.

## 1. CIFAR-10-C (Research Benchmark)
Our primary evaluation uses the **CIFAR-10-C** (Common Corruptions) dataset, which is the global standard for testing OOD (Out-of-Distribution) robustness in computer vision.

### Data Acquisition
We integrate with the Kaggle dataset `luckily66/cifar-10-c-2` via `kagglehub`. This ensures that all evaluations are:
- **Reproducible**: Following the exact mathematical parameters defined by Hendrycks et al.
- **Fair**: All severities (1-5) are pre-computed, eliminating any variance in noise implementation.

### Corruption Categories
The framework supports all 19 official categories, including:
- **Atmospheric**: Fog, Snow, Frost.
- **Sensor-based**: Gaussian Noise, Shot Noise, Impulse Noise.
- **Optic-based**: Motion Blur, Zoom Blur, Defocus Blur.

## 2. Synthetic Noise Pipeline
For training the **Denoising Autoencoder (DAE)**, we use a real-time synthetic noise pipeline implemented in `src/data/noise.py`.

### Why Synthetic?
Training a DAE requires **synchronized pairs** of (Noisy, Clean) images. While Kaggle provides the noisy images, the corresponding clean images must be manually aligned. Our synthetic pipeline allows:
1. **Perfect Alignment**: We apply noise on-the-fly to a clean image, creating a perfect target for reconstruction loss.
2. **Infinite Variety**: By varying seeds, the model never sees the exact same noise pattern twice, improving generalization.

### Implementation Details:
- **Gaussian Noise**: $\sigma \in [10, 100]$
- **Salt-and-Pepper**: Density $\in [0.02, 0.3]$
- **Low-Light (Poisson)**: Simulates photon counting noise by scaling down signal intensity before adding Poisson variance.

## 3. Usage inside `get_dataloader`
The `get_dataloader` function in `src/data/dataset.py` acts as the master orchestrator.

```python
# To benchmark on standard Kaggle data (evaluation mode)
loader = get_dataloader(noise_type='gaussian', severity=4, use_kaggle=True)

# To train a DAE (noisy + clean pairs)
loader = get_dataloader(noise_type='gaussian', severity=3, return_clean=True)
```

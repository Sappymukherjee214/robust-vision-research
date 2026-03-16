# System Architecture & API Reference

The project follows a modular "Model-Data-Trainer" architecture designed for extensibility and rigor.

## 1. Directory Structure

- `src/data/`: Handles dataset loading, Kaggle integration, and noise generation.
- `src/models/`: Contains the architecture definitions (ResNet, WideResNet, ViT, DAE).
- `src/utils/`: Generic training and evaluation loops.
- `reports/`: Permanent storage for experimental results and visualizations.

---

## 2. Core API Reference

### `src.data.dataset.get_dataloader`
The primary entry point for all data needs.
- **Parameters**: 
  - `noise_type`: (str) Type of corruption (e.g., 'gaussian').
  - `severity`: (int) Level 1 to 5.
  - `use_kaggle`: (bool) Toggle between official benchmarks and local synthetic noise.
  - `return_clean`: (bool) Essential for DAE training; returns `(noisy, clean, label)`.

### `src.models.denoisers.RobustClassifier`
A wrapper that implements the **Restore-then-Classify** logic.
- **Components**:
  - `denoiser`: Any `nn.Module` (typically DAE).
  - `classifier`: Any pre-trained image classifier.
- **Logic**: Automatically passes input through the denoiser, re-normalizes the output to match CIFAR-10 distribution, and performs inference.

### `src.utils.trainer.evaluate`
Robust evaluation loop that handles both standard classifiers and tuple-returning robust classifiers (via automatic tuple unpacking).

---

## 3. Model Specifications

### Denoising Autoencoder (DAE)
- **Encoder**: 2x (Conv2d + ReLU + MaxPool). Bottleneck features: 128 maps.
- **Decoder**: 2x (ConvTranspose2d + ReLU) + Sigmoid.
- **Input/Output**: Expects (3, 32, 32), Outputs (3, 32, 32) in range [0, 1].

### SimpleViT (Vision Transformer)
- **Patch Size**: 4x4 (result: 64 patches).
- **Embed Dim**: 128.
- **Attention Heads**: 4.
- **MLP Dim**: 512.
- **Logic**: Tailored for the low resolution of CIFAR-10 where standard 16x16 patching would result in too few tokens.

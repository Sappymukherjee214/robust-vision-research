# Research Visualization Guide

This project includes advanced visualization tools designed to provide qualitative evidence for model robustness and restoration.

## 1. Grad-CAM Interpretability
**Script**: `research_explainability.py`

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a heatmap showing which pixels contributed most to a model's classification decision.

### How to Interpret:
- **Red/Yellow Zones**: High influence. These should ideally center on the object (e.g., the wings of an airplane).
- **Blue Zones**: Low influence.
- **Base on Noisy**: You will often see the "hotspots" scattered across the background or locked onto noise spikes. This indicates the model is being "misled" by the corruption.
- **Robust Model**: After denoising, the hotspot should return to a "focal" state on the semantic center of the object.

## 2. DAE Reconstructions
**Script**: `visualize_reconstruction.py`

This plot compares three rows of images to evaluate the "Restoration Capability" of the Denoising Autoencoder.

- **Row 1 (Original)**: The ground truth clean image.
- **Row 2 (Noisy Input)**: The corrupted version (e.g., Gaussian Severity 4).
- **Row 3 (Reconstructed)**: The DAE's output.
  - **Success**: The image looks significantly cleaner and preserves the object's general shape and color.
  - **Failure**: The output is blurred or contains "hallucinated" artifacts.

## 3. Robustness Curves
**Script**: `compare_models.py`

- **X-Axis**: Noise Severity (1-5).
- **Y-Axis**: Accuracy (%).
- **Interpretation**: 
  - A steeper drop in the red line (Baseline) shows extreme vulnerability.
  - A higher blue line (Robust Model) proof of concept for the effectiveness of the DAE restoration layer.
  - The gap between the lines represents the **Robustness Gain**.

# [Leukemia Classifier - Deployed App](https://huggingface.co/spaces/Job6742/Leukemia-Classifier)

# 🧬 Leukemia Classification (ALL vs HEM)

This project implements a state-of-the-art hybrid architecture combining **Vision Transformers (ViT)**, **Kolmogorov-Arnold Network (KAN)** inspired layers, and **XGBoost** for high-precision classification of Leukemia (Acute Lymphoblastic Leukemia vs. Healthy/Normal).

## 🚀 Project Pipeline & Architecture

The development followed a multi-stage refinement process to ensure maximum feature extraction capability and classification robustness.

### 1. Data Processing
Images are pre-processed to fit the ViT input requirements:
- **Resizing**: All images are resized to $224 \times 224$ pixels.
- **Normalization**: Standardized using ImageNet statistics:
  $$\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$$

### 2. Feature Extraction: ViT-KAN Hybrid
Instead of using a standard Linear head, we implemented a custom **KAN-inspired head** on top of a `vit_base_patch16_224` backbone. 

**Backbone:** Vision Transformer (ViT)
The image is split into patches, embedded, and passed through transformer blocks using Multi-head Self-Attention (MSA).
$$z_0 = [x_{class}; x_p^1E; x_p^2E; \dots; x_p^NE] + E_{pos}$$

**Head:** KanModule
The standard MLP head is replaced with a non-linear mapping. For a feature vector $x$:
$$y = W_2 \cdot \text{ReLU}(W_1 \cdot x + b_1) + b_2$$
Where:
- $W_1 \in \mathbb{R}^{768 \times 512}$
- $W_2 \in \mathbb{R}^{512 \times 768}$

**Selection:** Class Token ($x_{class}$)
We extract the first token output (the CLS token) which serves as the global representation of the image features.

### 3. Classification: XGBoost Gradient Boosting
Rather than using a Softmax layer directly, the 768-dimensional class features are fed into an optimized **XGBoost** classifier.

**Why XGBoost?**
XGBoost provides superior handling of non-linear relationships in tabular feature data. It minimizes a regularized objective function:
$$\mathcal{L}(\phi) = \sum_i l(\hat{y}_i, y_i) + \sum_k \Omega(f_k)$$
where $\Omega(f) = \gamma T + \frac{1}{2}\lambda ||w||^2$ is the regularization term to prevent overfitting on specific images.

### 4. Metrics & Performance
The model achieved strong results on the validation set:
- **Accuracy**: ~84.11%
- **ROC AUC**: ~0.88
- **F1 Score**: ~0.71

---

## 🛠️ How to Use the Deployed App

1. **Visit the Space**: Click the link at the top of this README.
2. **Input Options**:
   - **Upload**: Choose a `.bmp`, `.jpg`, or `.png` file of a blood smear.
   - **URL**: Paste a raw image link from a GitHub repository.
3. **Classify**: Click the **"Classify Selected Image"** button.
4. **Result**: The app will display **ALL** (Leukemia) or **HEM** (Healthy) based on the ViT-KAN → XGBoost pipeline.

---
*Created for specialized NLP/CV Tutorial - Leukemia Detection Research.*

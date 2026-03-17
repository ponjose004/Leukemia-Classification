import os
import pickle
import torch
import torch.nn as nn
import timm
import numpy as np

from PIL import Image
from torchvision import transforms
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

# Ensure your .env (or defaults) point to these files:
# VIT_KAN_PATH=vit_kan_model.pth
# XGB_MODEL_PATH=xgb_model.pkl
load_dotenv()

class KanModule(nn.Module):
    """KAN head operating token‑wise on the ViT features."""
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        # x: (batch, tokens, in_features)
        x = self.fc1(x)            # → (batch, tokens, hidden)
        x = self.act(x)
        return self.fc2(x)         # → (batch, tokens, out_features)

class ViT_KAN_Model(nn.Module):
    """Vision Transformer backbone + custom KAN head."""
    def __init__(self, vit_name='vit_base_patch16_224', kan_hidden=512):
        super().__init__()
        # Load the ViT backbone without its pretrained head
        self.vit = timm.create_model(vit_name, pretrained=False)
        num_features = self.vit.head.in_features
        # Swap out the head for our KanModule
        self.vit.head = KanModule(in_features=num_features,
                                  hidden_features=kan_hidden,
                                  out_features=num_features)

    def forward(self, x):
        # forward_features returns (batch, tokens, dim)
        feats = self.vit.forward_features(x)
        # then our head is applied automatically in training code, but here:
        return self.vit.head(feats)

def load_model():
    """Load ViT-KAN weights and the pickled XGBoost model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(root, "model files")
    vit_default = os.path.join(model_dir, "vit_kan_model.pth")
    xgb_default = os.path.join(model_dir, "xgb_model.pkl")

    vit_path = os.getenv("VIT_KAN_PATH", vit_default)
    xgb_path = os.getenv("XGB_MODEL_PATH", xgb_default)
    hf_repo = os.getenv("HF_MODEL_REPO") # e.g. "username/repo"

    # If repo is provided and files are missing, try downloading from HF
    if hf_repo:
        if not os.path.exists(vit_path):
            try:
                print(f"Downloading ViT model from {hf_repo}...")
                vit_path = hf_hub_download(repo_id=hf_repo, filename="vit_kan_model.pth")
            except Exception as e:
                print(f"HF Download failed for ViT: {e}")

        if not os.path.exists(xgb_path):
            try:
                print(f"Downloading XGBoost model from {hf_repo}...")
                xgb_path = hf_hub_download(repo_id=hf_repo, filename="xgb_model.pkl")
            except Exception as e:
                # try secondary name
                try:
                    xgb_path = hf_hub_download(repo_id=hf_repo, filename="xgboost.pkl")
                except:
                    print(f"HF Download failed for XGBoost: {e}")

    if not os.path.exists(vit_path):
        raise FileNotFoundError(
            f"ViT model file not found at {vit_path}. Make sure vit_kan_model.pth exists in 'model files/' or set HF_MODEL_REPO/VIT_KAN_PATH."
        )
    if not os.path.exists(xgb_path):
        # fallback older name
        alt = os.path.join(model_dir, "xgboost.pkl")
        if os.path.exists(alt):
            xgb_path = alt
        else:
            raise FileNotFoundError(
                f"XGBoost model file not found at {xgb_path}. Make sure xgb_model.pkl exists in 'model files/' or set HF_MODEL_REPO/XGB_MODEL_PATH."
            )

    # 1) Build model & load weights
    model = ViT_KAN_Model().to(device)
    state_dict = torch.load(vit_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 2) Unpickle XGBoost
    with open(xgb_path, 'rb') as f:
        xgb_model = pickle.load(f)

    return model, xgb_model

def transform_image():
    """Match exactly the transforms you used during training."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std =[0.229, 0.224, 0.225]
        ),
    ])

def predict_image(pil_img, model, xgb_model, transform, device, class_names):
    """
    Given a PIL image, run it through the ViT-KAN→CLS extraction→XGBoost pipeline.
    Returns the predicted class name.
    """
    img = pil_img.convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)  # (1, C, H, W)

    model.eval()
    with torch.no_grad():
        features = model(tensor)                     # (1, tokens, feat_dim)

    cls_feats = features[:, 0, :].cpu().numpy().astype(np.float32)  # (1, feat_dim)
    idx = xgb_model.predict(cls_feats)[0]
    return class_names[idx]

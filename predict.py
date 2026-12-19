"""
Inference for the FCIS 2026 NN "Top-View Scene Classification" model.
Model: ViT-B/16 implemented from scratch in PyTorch (weights fine-tuned from timm ImageNet weights).

Usage:
    from predict import predict
    label, prob = predict("path/to/image.jpg")

Command line:
    python predict.py path/to/image.jpg
"""
import json
import os
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# ----------------------------------------------------------------------------
# Model definition (identical to the training notebook)
# ----------------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2          # 196
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                      # (B, 3, 224, 224)
        x = self.proj(x)                       # (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)       # (B, 196, 768)
        return x


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim=768, num_heads=12, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads                           # 64
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attn=False):
        B, N, C = x.shape                                          # (B, 197, 768)
        qkv = self.qkv(x)                                          # (B, 197, 2304)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)  # (B, 197, 3, 12, 64)
        qkv = qkv.permute(2, 0, 3, 1, 4)                           # (3, B, 12, 197, 64)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale              # (B, 12, 197, 197)
        attn = attn.softmax(dim=-1)
        attn_w = attn
        attn = self.attn_drop(attn)

        out = attn @ v                                             # (B, 12, 197, 64)
        out = out.transpose(1, 2).reshape(B, N, C)                 # (B, 197, 768)
        out = self.proj_drop(self.proj(out))
        return (out, attn_w) if return_attn else out


class MLP(nn.Module):
    def __init__(self, dim=768, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)                              # 3072
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=11,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0,
                 drop=0.0, attn_drop=0.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        n = self.patch_embed.num_patches                           # 196

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.pos_drop = nn.Dropout(drop)

        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop, attn_drop)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                                    # (B, 196, 768)
        cls = self.cls_token.expand(B, -1, -1)                     # (B, 1, 768)
        x = torch.cat([cls, x], dim=1)                             # (B, 197, 768)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)                                         # (B, 197, 768)
        x = self.norm(x)
        return x[:, 0]                                             # CLS token -> (B, 768)

    def forward(self, x):
        return self.head(self.forward_features(x))                # (B, num_classes)


# ----------------------------------------------------------------------------
# Config / preprocessing (same as validation and test preprocessing in training)
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "best_vit_custom.pth")

with open(os.path.join(HERE, "class_indices.json"), encoding="utf-8") as f:
    _ci = json.load(f)
IDX_TO_CLASS = {int(k): v for k, v in _ci["idx_to_class"].items()}
NUM_CLASSES = len(IDX_TO_CLASS)

with open(os.path.join(HERE, "preprocessing.json"), encoding="utf-8") as f:
    _pp = json.load(f)
IMG_SIZE = _pp["img_size"]

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_pp["mean"], _pp["std"]),
])

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None


def load_model(device=_DEVICE):
    """Build the model and load the trained weights (cached after the first call)."""
    global _MODEL
    if _MODEL is None:
        model = VisionTransformer(img_size=IMG_SIZE, num_classes=NUM_CLASSES)
        state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        _MODEL = model.to(device).eval()
    return _MODEL


def _tta_views(x):
    """8 views: 4 rotations x (no flip / horizontal flip). x: (1, 3, H, W)."""
    views = []
    for k in range(4):
        for flip in (False, True):
            v = torch.rot90(x, k, dims=(2, 3))
            if flip:
                v = torch.flip(v, dims=(3,))
            views.append(v)
    return torch.cat(views, dim=0)


@torch.no_grad()
def predict(image_path, tta=True, return_all=False):
    """
    Predict the scene class of one image.

    Args:
        image_path: path to an image file.
        tta: True = average 8 views (same as the final submission); False = single view.
        return_all: True = also return {class_name: probability} for all classes.

    Returns:
        (class_name, probability)  or  (class_name, probability, all_probs) if return_all=True
    """
    model = load_model()
    image = Image.open(image_path).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(_DEVICE)          # (1, 3, 224, 224)
    batch = _tta_views(x) if tta else x

    if _DEVICE.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(batch)
    else:
        logits = model(batch)

    probs = logits.float().softmax(dim=1).mean(dim=0)       # (num_classes,)
    idx = int(probs.argmax())
    label, prob = IDX_TO_CLASS[idx], float(probs[idx])

    if return_all:
        all_probs = {IDX_TO_CLASS[i]: float(p) for i, p in enumerate(probs)}
        return label, prob, all_probs
    return label, prob


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.jpg")
        sys.exit(1)
    label, prob = predict(sys.argv[1])
    print(f"{label}  ({prob:.4f})")

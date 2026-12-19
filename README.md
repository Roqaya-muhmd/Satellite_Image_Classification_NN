# ViT-B/16 (custom, from scratch) — FCIS 2026 NN: Top-View Scene Classification

## Folder contents
| File | What it is |
|---|---|
| `best_vit_custom.pth` | Final trained weights (PyTorch `state_dict`) — copy it here from the Kaggle notebook Output |
| `class_indices.json` | Class order: `class_to_idx` and `idx_to_class` (11 classes, alphabetical) |
| `preprocessing.json` | Exact preprocessing: resize to 224x224, RGB, /255, ImageNet mean/std, TTA description |
| `predict.py` | Model definition + `predict(image_path)` that returns `(class_name, probability)` |
| `requirements.txt` | Library versions |

## Usage
```python
from predict import predict
label, prob = predict("some_image.jpg")                    # with TTA (same as the final submission)
label, prob = predict("some_image.jpg", tta=False)         # single view, faster
label, prob, all_probs = predict("some_image.jpg", return_all=True)
```
```
python predict.py some_image.jpg
```

## Model details
- ViT-B/16, implemented from scratch in PyTorch, initialized from public ImageNet weights (timm `vit_base_patch16_224`) and fully fine-tuned.
- Input: 224x224 RGB, normalized with ImageNet mean/std.
- Validation accuracy: about 98.6% (80/20 stratified split, seed 42, with TTA).

## Get the exact library versions (run once in the Kaggle notebook, then paste into requirements.txt)
```python
import torch, torchvision, PIL
print(f"torch=={torch.__version__.split('+')[0]}")
print(f"torchvision=={torchvision.__version__.split('+')[0]}")
print(f"Pillow=={PIL.__version__}")
```

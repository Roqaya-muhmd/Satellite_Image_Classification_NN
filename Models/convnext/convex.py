import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import train_test_split

ROOT = "Data"
IMG = 160
BS = 64
EPOCHS = 100
LR = 1e-3

WD = 0.05
WARMUP = 5
DEPTHS = (2, 2, 6, 2)
DIMS = (48, 96, 192, 384)
DROP_PATH = 0.1
SEED = 42
dev = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def load_one(path):
    img = Image.open(path).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    return np.asarray(img)


def load_images(folder, ids):
    paths = [f"{folder}/{i}.jpg" for i in ids]
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(load_one, paths))
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()


labels = pd.read_csv(f"{ROOT}/labels.csv")
test_df = pd.read_csv(f"{ROOT}/test.csv")
names = sorted(labels.label.unique())
name_to_idx = {n: i for i, n in enumerate(names)}
labels["y"] = labels.label.map(name_to_idx)

tr_df, va_df = train_test_split(labels, test_size=0.2, stratify=labels.y, random_state=SEED)

print("loading images...")
x_tr = load_images(f"{ROOT}/data", tr_df.image_id.tolist())
x_va = load_images(f"{ROOT}/data", va_df.image_id.tolist())
x_te = load_images(f"{ROOT}/test", test_df.image_id.tolist())
y_tr = torch.tensor(tr_df.y.values)
y_va = torch.tensor(va_df.y.values)
print(x_tr.shape, x_va.shape, x_te.shape)

mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def normalize(x):
    return (x - mean) / std


def augment(xb):
    x = xb.to(dev).float() / 255
    n = x.shape[0]
    s = random.uniform(0.6, 1.0)
    size = int(IMG * s)
    top = random.randint(0, IMG - size)
    left = random.randint(0, IMG - size)
    x = x[:, :, top:top + size, left:left + size]
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    hflip = torch.rand(n, device=dev) < 0.5
    vflip = torch.rand(n, device=dev) < 0.5
    x = torch.where(hflip.view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(vflip.view(-1, 1, 1, 1), x.flip(2), x)
    x = torch.rot90(x, random.randint(0, 3), (2, 3))
    b = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b
    x = x.clamp(0, 1)
    return normalize(x)


def prep_eval(xb):
    return normalize(xb.to(dev).float() / 255)


def build_model(num_classes):
    m = nn.Module()
    m.stem = nn.Conv2d(3, DIMS[0], 4, stride=4)
    m.stem_norm = nn.LayerNorm(DIMS[0], eps=1e-6)
    m.blocks = nn.ModuleList()
    m.gammas = nn.ParameterList()
    m.downs = nn.ModuleList()
    m.down_norms = nn.ModuleList()
    for i in range(4):
        dim = DIMS[i]
        if i > 0:
            m.down_norms.append(nn.LayerNorm(DIMS[i - 1], eps=1e-6))
            m.downs.append(nn.Conv2d(DIMS[i - 1], dim, 2, stride=2))
        for j in range(DEPTHS[i]):
            m.blocks.append(nn.ModuleList([
                nn.Conv2d(dim, dim, 7, padding=3, groups=dim),
                nn.LayerNorm(dim, eps=1e-6),
                nn.Linear(dim, 4 * dim),
                nn.Linear(4 * dim, dim),
            ]))
            m.gammas.append(nn.Parameter(1e-6 * torch.ones(dim)))
    m.final_norm = nn.LayerNorm(DIMS[-1], eps=1e-6)
    m.head = nn.Linear(DIMS[-1], num_classes)
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    return m


drop_rates = torch.linspace(0, DROP_PATH, sum(DEPTHS)).tolist()


def channel_norm(norm, x):
    return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def forward(m, x, train):
    x = channel_norm(m.stem_norm, m.stem(x))
    k = 0
    for i in range(4):
        if i > 0:
            x = m.downs[i - 1](channel_norm(m.down_norms[i - 1], x))
        for j in range(DEPTHS[i]):
            dw, norm, pw1, pw2 = m.blocks[k]
            y = dw(x).permute(0, 2, 3, 1)
            y = pw2(F.gelu(pw1(norm(y)))) * m.gammas[k]
            y = y.permute(0, 3, 1, 2)
            if train and drop_rates[k] > 0:
                keep = 1 - drop_rates[k]
                mask = torch.empty(y.shape[0], 1, 1, 1, device=y.device).bernoulli_(keep)
                y = y * mask / keep
            x = x + y
            k += 1
    x = m.final_norm(x.mean((2, 3)))
    return m.head(x)


model = build_model(len(names)).to(dev)
print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)

decay = [p for p in model.parameters() if p.ndim > 1]
no_decay = [p for p in model.parameters() if p.ndim <= 1]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}], lr=LR
)
steps_per_epoch = len(x_tr) // BS
total_steps = EPOCHS * steps_per_epoch
warm_steps = WARMUP * steps_per_epoch


def lr_at(step):
    if step < warm_steps:
        return LR * (step + 1) / warm_steps
    p = (step - warm_steps) / (total_steps - warm_steps)
    return LR * 0.5 * (1 + np.cos(np.pi * p))


scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")


@torch.no_grad()
def evaluate(x_all, y_all):
    model.eval()
    correct = 0
    for i in range(0, len(x_all), 128):
        xb = prep_eval(x_all[i:i + 128])
        yb = y_all[i:i + 128].to(dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = forward(model, xb, False)
        correct += (out.argmax(1) == yb).sum().item()
    return correct / len(x_all)


best = 0
step = 0
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(x_tr))
    total_loss = 0
    for b in range(steps_per_epoch):
        idx = perm[b * BS:(b + 1) * BS]
        xb = augment(x_tr[idx])
        yb = y_tr[idx].to(dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(dev, enabled=dev == "cuda"):
            loss = F.cross_entropy(forward(model, xb, True), yb, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        total_loss += loss.item()
        step += 1
    acc = evaluate(x_va, y_va)
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "../../../convnext_scratch_best.pt")
    print(f"epoch {ep + 1} | loss {total_loss / steps_per_epoch:.4f} | val acc {acc:.4f} | best {best:.4f}")


model.load_state_dict(torch.load("../../../convnext_scratch_best.pt"))
model.eval()


@torch.no_grad()
def predict_probs(x_all):
    outs = []
    for i in range(0, len(x_all), 128):
        xb = prep_eval(x_all[i:i + 128])
        p = 0
        for k in range(4):
            for flip in (False, True):
                xx = torch.rot90(xb, k, (2, 3))
                if flip:
                    xx = xx.flip(3)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    p = p + F.softmax(forward(model, xx, False).float(), 1)
        outs.append((p / 8).cpu())
    return torch.cat(outs)


probs = predict_probs(x_te)
torch.save(probs, "convnext_scratch_test_probs.pt")
test_df["label"] = [names[i] for i in probs.argmax(1).tolist()]
test_df[["image_id", "label"]].to_csv("submission.csv", index=False)
print("saved submission.csv")
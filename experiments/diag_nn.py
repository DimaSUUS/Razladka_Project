import _path
"""Диагностика обученной модели: что она реально предсказывает?"""
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from collections import Counter

import sys; sys.path.insert(0, '.')
from train_nn import WindowDataset, CPModel

device = 'cpu'
ckpt = torch.load('data/reports/nn_training/best_model.pt',
                  map_location=device, weights_only=False)
model = CPModel().to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"Loaded epoch: {ckpt['epoch']}, val: {ckpt.get('val_metrics', {})}")

ds = WindowDataset(Path('data/reports/nn_dataset/test'))
loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False)

all_pred, all_conf, all_mask, all_y = [], [], [], []
with torch.no_grad():
    for batch in loader:
        logits = model(batch['x'].to(device))
        proba = F.softmax(logits, dim=-1)
        all_pred.append(proba.argmax(-1).cpu().numpy())
        all_conf.append(proba.max(-1).values.cpu().numpy())
        all_mask.append(batch['mask'].numpy())
        all_y.append(batch['y_bin'].numpy())

pred = np.concatenate(all_pred)
conf = np.concatenate(all_conf)
mask = np.concatenate(all_mask)
y = np.concatenate(all_y)

print("\n=== Predicted bin distribution (top 10) ===")
for b, c in Counter(pred).most_common(10):
    label = 'CENSORED' if b == 36 else f'bin {b} ([{b*5+1}-{b*5+5}]d)'
    print(f'  {label:>20}: {c:6d} ({c/len(pred):5.1%})')

print("\n=== True bin distribution (top 10) ===")
for b, c in Counter(y).most_common(10):
    label = 'CENSORED' if b == 36 else f'bin {b} ([{b*5+1}-{b*5+5}]d)'
    print(f'  {label:>20}: {c:6d} ({c/len(y):5.1%})')

print("\n=== Confidence stats ===")
print(f'  mean: {conf.mean():.3f}, median: {np.median(conf):.3f}')
print(f'  max:  {conf.max():.3f}, min: {conf.min():.3f}')
print(f'  std:  {conf.std():.3f}')

# Какой % top-k по уверенности — censored?
order = np.argsort(-conf)
for k in (10, 50, 100, 500):
    top_k = order[:k]
    n_censored = (pred[top_k] == 36).sum()
    n_correct = sum(1 for i in top_k if mask[i] == 1 and abs(pred[i]*5+2.5 - (y[i]*5+2.5)) <= 5)
    print(f'  top-{k}: censored={n_censored}/{k}, correct={n_correct}')

# Macro-F1 по классам
from sklearn.metrics import f1_score
print(f'\nMacro-F1: {f1_score(y, pred, average="macro", zero_division=0):.4f}')
print(f'Weighted-F1: {f1_score(y, pred, average="weighted", zero_division=0):.4f}')
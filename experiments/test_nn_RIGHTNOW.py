import _path
import numpy as np, torch, json
from pathlib import Path
import sys
sys.path.insert(0, '.')
from train_nn import WindowDataset, CPModel
import torch.nn.functional as F

device = 'cpu'
ckpt = torch.load('data/reports/nn_training/best_model.pt', map_location=device, weights_only=False)
model = CPModel().to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()

ds = WindowDataset(Path('data/reports/nn_dataset/test'))
loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False)

all_pred, all_proba_max = [], []
with torch.no_grad():
    for batch in loader:
        logits = model(batch['x'].to(device))
        proba = F.softmax(logits, dim=-1)
        all_pred.append(proba.argmax(dim=-1).cpu().numpy())
        all_proba_max.append(proba.max(dim=-1).values.cpu().numpy())

pred = np.concatenate(all_pred)
conf = np.concatenate(all_proba_max)
unique, counts = np.unique(pred, return_counts=True)

print('Distribution of predicted bins (top 10):')
for u, c in sorted(zip(unique, counts), key=lambda x: -x[1])[:10]:
    label = 'CENSORED' if u == 36 else f'bin {u} ([{u*5+1}-{u*5+5}]d)'
    print(f'  {label:>20}: {c:6d} ({c/len(pred):.1%})')
print(f'\nMean confidence: {conf.mean():.3f}')
print(f'Max confidence:  {conf.max():.3f}')
print(f'Min confidence:  {conf.min():.3f}')
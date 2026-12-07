"""Предсказание пятидневки, в которую попадёт следующая точка разладки.

Цель — номер ячейки, не «когда-нибудь в ближайшие 60 дней»:
  bin k покрывает дни [5k+1, 5k+5], k = 0..35
  bin 36 — в горизонте 180 дней точки нет (censored)

Главная метрика на окнах, где точка есть: доля попаданий ровно в эту ячейку.
Рядом с ней считается точность уверенных ответов: модель называет конкретную
пятидневку, и эта пятидневка верна.

Usage:
    python train_nn.py --epochs 30 --batch-size 64
    python train_nn.py --epochs 5 --train-subset 20000
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

import config

WINDOW = 200
BIN_SIZE = 5
N_BINS = 36
CENSORED_BIN = 36
N_CLASSES = N_BINS + 1


class WindowDataset(Dataset):
    """Читает X.npy через mmap. Цель — номер пятидневной ячейки."""

    def __init__(self, split_dir: Path):
        self.X = np.load(split_dir / "X.npy", mmap_mode="r")
        self.y_bin = np.load(split_dir / "y_bin.npy").astype(np.int64)
        self.y_tau = np.load(split_dir / "y_tau.npy")
        self.mask = np.load(split_dir / "mask.npy")
        source_path = split_dir / "source.npy"
        self.source = np.load(source_path, allow_pickle=True) if source_path.exists() else None
        self.n = len(self.y_bin)
        if self.X.shape[0] != self.n:
            raise ValueError(f"{split_dir}: X {self.X.shape[0]} окон, меток {self.n}")

    def __len__(self):
        return self.n

    def __getitem__(self, i: int):
        x = np.array(self.X[i], dtype=np.float32, copy=True)
        x = np.transpose(x, (1, 0))
        is_real = 0
        if self.source is not None:
            is_real = int(self.source[i] == "real")
        return {
            "x": torch.from_numpy(x),
            "y_bin": int(self.y_bin[i]),
            "mask": int(self.mask[i]),
            "is_real": is_real,
        }


class GLU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim * 2)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.padding, 0)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, 3, dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = CausalConv1d(out_ch, out_ch, 3, dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = self.drop(F.relu(self.bn1(self.conv1(x))))
        out = self.drop(F.relu(self.bn2(self.conv2(out))))
        return out + self.res(x)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(-1)


class CPModel(nn.Module):
    """TCN, 6 блоков. Голова — 37 логитов: 36 пятидневок и censored."""

    def __init__(self, n_features: int, n_classes: int = N_CLASSES,
                 channels: tuple[int, ...] = (32, 64, 64, 64, 64, 64)):
        super().__init__()
        self.glu = GLU(n_features, channels[0])
        self.blocks = nn.ModuleList()
        prev = channels[0]
        for i, ch in enumerate(channels):
            self.blocks.append(TCNBlock(prev, ch, dilation=2 ** i))
            prev = ch
        self.se = SEBlock(channels[-1])
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(channels[-1], n_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.glu(x)
        x = x.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.se(x)
        x = x[:, :, -1]
        x = self.drop(x)
        return self.head(x)


class SoftNeighborLoss(nn.Module):
    """Кросс-энтропия по мягкой метке: соседние пятидневки почти не штраф.

    Точная ячейка остаётся центром. Промах на одну ячейку получает градиент,
    а не такой же ноль, как промах на полгода.
    """

    def __init__(self, sigma: float = 1.5, n_classes: int = N_CLASSES):
        super().__init__()
        self.sigma = sigma
        self.n_classes = n_classes

    def forward(self, logits, target):
        log_p = F.log_softmax(logits, dim=-1)
        classes = torch.arange(self.n_classes, device=logits.device).view(1, -1)
        dist = classes - target.unsqueeze(1)
        soft = torch.exp(-0.5 * (dist.float() / self.sigma) ** 2)
        soft = soft.clone()
        soft[:, CENSORED_BIN] = 0.0
        known = target < CENSORED_BIN
        soft[~known] = 0.0
        soft[~known, CENSORED_BIN] = 1.0
        soft = soft / soft.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return -(soft * log_p).sum(dim=1).mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        log_p = F.log_softmax(logits, dim=-1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -(1 - pt) ** self.gamma * log_pt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    weights = np.zeros(N_CLASSES, dtype=np.float32)
    present = counts > 0
    weights[present] = 1.0 / counts[present]
    cap = float(np.median(weights[present]) * 5) if present.any() else 1.0
    weights = np.minimum(weights, cap)
    if weights[present].mean() > 0:
        weights[present] /= weights[present].mean()
    return torch.from_numpy(weights)


def _sample_weights(dataset: Dataset) -> torch.Tensor:
    """Баланс ячеек. Реальные окна и синтетика получают равный суммарный вес."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        index = np.asarray(dataset.indices)
    else:
        base = dataset
        index = np.arange(len(dataset))
    y = base.y_bin[index]
    weights = _class_weights(y).numpy()
    sample = weights[y].astype(np.float64)
    if base.source is not None:
        source = base.source[index]
        real = source == "real"
        n_real = int(real.sum())
        n_synth = int((~real).sum())
        if n_real and n_synth:
            sample[real] *= n_synth / n_real
    return torch.from_numpy(sample)


def evaluate(model, loader, device: str) -> dict:
    model.eval()
    probas, ys, masks, reals = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["x"].to(device, non_blocking=True))
            probas.append(torch.softmax(logits, dim=-1).cpu().numpy())
            ys.append(batch["y_bin"].numpy())
            masks.append(batch["mask"].numpy())
            reals.append(batch["is_real"].numpy())
    proba = np.concatenate(probas)
    y = np.concatenate(ys)
    mask = np.concatenate(masks).astype(bool)
    real = np.concatenate(reals).astype(bool)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)

    known = mask & (y < CENSORED_BIN)
    known_real = known & real
    exact = pred[known] == y[known] if known.any() else np.array([], dtype=bool)
    exact_real = pred[known_real] == y[known_real] if known_real.any() else np.array([], dtype=bool)
    within = np.abs(pred[known_real] - y[known_real]) <= 1 if known_real.any() else np.array([], dtype=bool)
    metrics = {
        "n_windows": int(len(y)),
        "n_known": int(known.sum()),
        "n_known_real": int(known_real.sum()),
        "exact_bin_hit": float(exact.mean()) if len(exact) else 0.0,
        "exact_bin_hit_real": float(exact_real.mean()) if len(exact_real) else 0.0,
        "within_1_bin_real": float(within.mean()) if len(within) else 0.0,
        "censored_accuracy": float((pred[~mask] == CENSORED_BIN).mean()) if (~mask).any() else 0.0,
    }
    # Модель назвала конкретную пятидневку. Доля таких ответов, где ячейка верна.
    pointed = pred != CENSORED_BIN
    for threshold in (0.3, 0.5, 0.7):
        chosen = pointed & (conf >= threshold)
        if chosen.any():
            hit = (pred[chosen] == y[chosen]) & mask[chosen]
            metrics[f"cell_precision@{threshold:.1f}"] = float(hit.mean())
            metrics[f"cell_calls@{threshold:.1f}"] = int(chosen.sum())
        else:
            metrics[f"cell_precision@{threshold:.1f}"] = 0.0
            metrics[f"cell_calls@{threshold:.1f}"] = 0
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path,
                        default=config.REPORTS_DIR / "nn_dataset_panel")
    parser.add_argument("--out-dir", type=Path,
                        default=config.REPORTS_DIR / "nn_training_panel")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7,
                        help="early stopping по val exact_bin_hit")
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--real-only", action="store_true",
                        help="учить и проверять только на реальных рядах")
    parser.add_argument("--soft-neighbor", action="store_true",
                        help="мягкая метка: соседние пятидневки почти не штраф")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Target: 5-day bin, horizon {N_BINS * BIN_SIZE} days, classes {N_CLASSES}")

    train_ds = WindowDataset(args.data_dir / "train")
    val_ds = WindowDataset(args.data_dir / "val")
    test_ds = WindowDataset(args.data_dir / "test")
    n_features = int(train_ds.X.shape[-1])
    print(f"Train: {len(train_ds):>7,} | Val: {len(val_ds):>6,} | Test: {len(test_ds):>6,}")
    print(f"Features: {n_features}")

    if args.real_only:
        def _real_subset(ds: WindowDataset) -> Subset:
            idx = np.flatnonzero(ds.source == "real")
            return Subset(ds, idx.tolist())
        train_ds = _real_subset(train_ds)
        val_ds = _real_subset(val_ds)
        test_ds = _real_subset(test_ds)
        print(f"Real only: train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,}")

    if args.train_subset and args.train_subset < len(train_ds):
        idx = np.random.default_rng(42).choice(len(train_ds), args.train_subset, replace=False)
        train_ds = Subset(train_ds, idx.tolist())
        print(f"Train subset: {args.train_subset:,}")

    sampler = WeightedRandomSampler(_sample_weights(train_ds), num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=0)

    model = CPModel(n_features=n_features).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    y_for_weights = train_ds.dataset.y_bin[train_ds.indices] if isinstance(train_ds, Subset) else train_ds.y_bin
    if args.soft_neighbor:
        loss_fn = SoftNeighborLoss()
        print("Loss: soft neighbor (sigma=1.5)")
    else:
        loss_fn = FocalLoss(weight=_class_weights(y_for_weights).to(device))
        print("Loss: focal")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_hit = -1.0
    patience_counter = 0
    print("\n=== Training ===")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y_bin"].to(device, non_blocking=True)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()
        train_loss = total_loss / max(n_batches, 1)
        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch:2d} | loss={train_loss:.4f} | "
              f"val exact={val_metrics['exact_bin_hit']:.3f} "
              f"real={val_metrics['exact_bin_hit_real']:.3f} "
              f"real±1={val_metrics['within_1_bin_real']:.3f} "
              f"cell@0.5={val_metrics['cell_precision@0.5']:.3f} "
              f"({val_metrics['cell_calls@0.5']} calls) "
              f"| {elapsed:4.0f}s")
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics, "elapsed_s": elapsed})
        gc.collect()
        current = (val_metrics["exact_bin_hit_real"] if val_metrics["n_known_real"]
                   else val_metrics["exact_bin_hit"])
        if current > best_hit + 1e-4:
            best_hit = current
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "n_features": n_features,
                "n_classes": N_CLASSES,
                "val_metrics": val_metrics,
            }, args.out_dir / "best_model.pt")
            print(f"  → new best (exact bin hit={current:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print("\n=== Test (best model) ===")
    ckpt = torch.load(args.out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"  {key:24s}: {value:.4f}")
        else:
            print(f"  {key:24s}: {value}")
    test_metrics["best_epoch"] = ckpt["epoch"]
    test_metrics["n_params"] = n_params
    test_metrics["n_features"] = n_features
    test_metrics["bin_size_days"] = BIN_SIZE
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest model: {args.out_dir / 'best_model.pt'}")
    print(f"Metrics:    {args.out_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()

"""
train_lstm.py
-------------
Trains a 2-layer LSTM temporal classifier on pose sequence windows.

Input:  datasets/sequences/X.npy   [N, 30, 6]
        datasets/sequences/y.npy   [N]        (0=drowning, 1=swimming)

Output: models/lstm_drowning.pt   ← loaded by drowning_scorer.py

Run after extract_pose_sequences.py:
    python train_lstm.py
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path

ROOT      = Path(__file__).parent
SEQ_DIR   = ROOT / "datasets" / "sequences"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_OUT = MODEL_DIR / "lstm_drowning.pt"

# ── Hyperparameters ────────────────────────────────────────────────────────────
INPUT_SIZE  = 6      # features per frame
SEQ_LEN     = 30    # frames per window
HIDDEN      = 128
N_LAYERS    = 2
N_CLASSES   = 2     # drowning, swimming
DROPOUT     = 0.35
BATCH_SIZE  = 32
EPOCHS      = 80
LR          = 1e-3
VAL_SPLIT   = 0.20
SEED        = 42
PATIENCE    = 15    # early stopping


# ── Model ──────────────────────────────────────────────────────────────────────
class DrowningLSTM(nn.Module):
    """
    2-layer bidirectional LSTM for temporal drowning classification.
    Input:  [batch, seq_len, input_size]
    Output: [batch, n_classes]   (raw logits)
    """

    def __init__(self, input_size=INPUT_SIZE, hidden=HIDDEN,
                 n_layers=N_LAYERS, n_classes=N_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.norm  = nn.LayerNorm(hidden * 2)
        self.drop  = nn.Dropout(dropout)
        self.head  = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)       # [B, T, H*2]
        out    = out[:, -1, :]      # last timestep
        out    = self.norm(out)
        out    = self.drop(out)
        return self.head(out)


# ── Training loop ──────────────────────────────────────────────────────────────
def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("  LSTM Drowning Classifier — Training")
    print(f"  Device  : {device}")
    print(f"  Model   : {MODEL_OUT}")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────────
    x_path = SEQ_DIR / "X.npy"
    y_path = SEQ_DIR / "y.npy"
    if not x_path.exists():
        print("❌ datasets/sequences/X.npy not found.")
        print("   Run:  python extract_pose_sequences.py  first!")
        sys.exit(1)

    X = torch.tensor(np.load(x_path), dtype=torch.float32)
    y = torch.tensor(np.load(y_path), dtype=torch.long)

    print(f"\nDataset: {len(X)} sequences  shape={tuple(X.shape)}")
    for cls_id, cls_name in enumerate(["drowning", "swimming"]):
        n = (y == cls_id).sum().item()
        print(f"  {cls_name}: {n} ({n/len(y)*100:.1f}%)")

    if len(X) < 20:
        print("\n⚠️  Very few sequences — results may be unreliable.")
        print("   Record longer videos or add more video files.")

    # ── Class weighting (handle imbalance) ────────────────────────────────────
    counts    = torch.bincount(y).float()
    weights   = (1.0 / (counts + 1e-6))
    weights   = weights / weights.sum() * len(counts)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    # ── Train/val split ────────────────────────────────────────────────────────
    dataset  = TensorDataset(X, y)
    n_val    = max(1, int(len(dataset) * VAL_SPLIT))
    n_train  = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED),
    )

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0)

    print(f"\nTrain: {n_train}  |  Val: {n_val}")

    # ── Model + optimiser ─────────────────────────────────────────────────────
    model = DrowningLSTM().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_val_acc  = 0.0
    best_epoch    = 0
    no_improve    = 0

    print(f"\n{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  "
          f"{'Val Loss':>8}  {'Val Acc':>7}  {'LR':>8}")
    print("-" * 62)

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            t_loss    += loss.item() * len(yb)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_total   += len(yb)

        # Val
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                v_loss    += criterion(logits, yb).item() * len(yb)
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total   += len(yb)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        t_l   = t_loss / t_total
        v_l   = v_loss / v_total
        lr    = sched.get_last_lr()[0]
        sched.step()

        print(f"{epoch:>6}  {t_l:>10.4f}  {t_acc:>8.1%}  "
              f"{v_l:>8.4f}  {v_acc:>6.1%}  {lr:>8.6f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_epoch   = epoch
            no_improve   = 0
            torch.save({
                "epoch":     epoch,
                "model_state": model.state_dict(),
                "val_acc":   v_acc,
                "input_size": INPUT_SIZE,
                "seq_len":   SEQ_LEN,
                "hidden":    HIDDEN,
                "n_layers":  N_LAYERS,
                "n_classes": N_CLASSES,
                "classes":   ["drowning", "swimming"],
            }, MODEL_OUT)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n[Early stop] No improvement for {PATIENCE} epochs.")
                break

    print(f"\n✅ Best val acc: {best_val_acc:.1%}  (epoch {best_epoch})")
    print(f"   Model saved: {MODEL_OUT}")
    print("\nNext step:")
    print("  python DrownDetect.py --overhead videos/drowning_1.mp4")
    print("  (LSTM model will be loaded automatically by drowning_scorer.py)")


if __name__ == "__main__":
    train()

"""
Resumable training loop for the Fashion-MNIST CNN.

Why resumable: each invocation of this script is a separate short process (this
sandbox does not keep background processes alive between tool calls, and each
call is wall-clock limited), so training happens in short bursts. This script
saves a full checkpoint (model + optimizer state + epoch count + metric
history) after every epoch and resumes from it automatically if one exists.
Run it repeatedly -- e.g. `python3 train.py --epochs 3` -- until
`history["epoch"]` reaches MAX_EPOCHS.

Usage:
    python3 train.py --epochs 3          # trains up to 3 more epochs this call
    python3 train.py --epochs 3 --max-epochs 15   # stop once 15 total reached
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import get_loaders
from model import SimpleCNN

CKPT_DIR = Path("checkpoints")
CKPT_PATH = CKPT_DIR / "checkpoint.pt"
BEST_PATH = CKPT_DIR / "best_model.pt"
HISTORY_PATH = CKPT_DIR / "history.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            loss = criterion(out, yb)
            total_loss += loss.item() * xb.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
    return total_loss / total, correct / total


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total


def load_checkpoint(model, optimizer):
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"]
        best_val_acc = ckpt["best_val_acc"]
        print(f"Resumed from checkpoint at epoch {start_epoch} (best val acc so far: {best_val_acc:.4f})")
    else:
        start_epoch = 0
        best_val_acc = 0.0
        print("No checkpoint found, starting fresh.")
    return start_epoch, best_val_acc


def load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return []


def save_history(history):
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2, help="epochs to train this invocation")
    parser.add_argument("--max-epochs", type=int, default=15, help="stop once this many total epochs reached")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    CKPT_DIR.mkdir(exist_ok=True)

    torch.manual_seed(42)
    train_loader, val_loader, _ = get_loaders(batch_size=args.batch_size)

    model = SimpleCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch, best_val_acc = load_checkpoint(model, optimizer)
    history = load_history()

    if start_epoch >= args.max_epochs:
        print(f"Already at {start_epoch}/{args.max_epochs} epochs. Nothing to do.")
        return

    epochs_to_run = min(args.epochs, args.max_epochs - start_epoch)
    print(f"Training epochs {start_epoch + 1}..{start_epoch + epochs_to_run} "
          f"(target {args.max_epochs}), device={DEVICE}")

    for i in range(epochs_to_run):
        epoch = start_epoch + i + 1
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seconds": round(elapsed, 1),
        })
        print(f"epoch {epoch:2d}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  ({elapsed:.1f}s)")

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save({"model_state": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, BEST_PATH)

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
        }, CKPT_PATH)
        save_history(history)

    final_epoch = start_epoch + epochs_to_run
    print(f"\nDone this invocation: now at {final_epoch}/{args.max_epochs} epochs. "
          f"Best val acc so far: {best_val_acc:.4f}")
    if final_epoch < args.max_epochs:
        print("Run again with the same command to continue training.")
    else:
        print("Training complete. Run evaluate.py for final test-set metrics and figures.")


if __name__ == "__main__":
    main()

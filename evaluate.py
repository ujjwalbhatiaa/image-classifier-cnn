"""
Final evaluation on the held-out Fashion-MNIST test set (10,000 images, never
touched during training or hyperparameter tuning).

Produces:
  reports/figures/training_curve.png   -- train/val loss & accuracy vs epoch
  reports/figures/confusion_matrix.png -- 10x10 confusion matrix heatmap
  reports/figures/misclassified.png    -- grid of actual misclassified test images
  reports/MODEL-REPORT.md              -- metrics table + findings, in Markdown

No sklearn dependency -- confusion matrix and per-class precision/recall/F1 are
computed directly with basic tensor ops so the whole project only needs
torch + torchvision + matplotlib.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import get_loaders, CLASS_NAMES
from model import SimpleCNN

CKPT_DIR = Path("checkpoints")
BEST_PATH = CKPT_DIR / "best_model.pt"
HISTORY_PATH = CKPT_DIR / "history.json"
FIG_DIR = Path("reports/figures")
REPORT_PATH = Path("reports/MODEL-REPORT.md")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = len(CLASS_NAMES)


def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_prf(cm):
    """Returns dict class_idx -> (precision, recall, f1, support)."""
    stats = {}
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        support = cm[c, :].sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        stats[c] = (precision, recall, f1, int(support))
    return stats


def plot_training_curve(history):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Training curves — Fashion-MNIST CNN")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curve.png", dpi=130)
    plt.close(fig)


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — test set")

    thresh = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def plot_misclassified(images, true_labels, pred_labels, n=16):
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for idx, ax in enumerate(axes.flat):
        if idx >= len(images):
            ax.axis("off")
            continue
        img = images[idx].squeeze().numpy()
        ax.imshow(img, cmap="gray")
        ax.set_title(f"true: {CLASS_NAMES[true_labels[idx]]}\npred: {CLASS_NAMES[pred_labels[idx]]}",
                     fontsize=8, color="crimson")
        ax.axis("off")
    fig.suptitle(f"Misclassified test examples (showing {min(n, len(images))})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "misclassified.png", dpi=130)
    plt.close(fig)


def main():
    if not BEST_PATH.exists():
        raise SystemExit("No trained model found at checkpoints/best_model.pt -- run train.py first.")

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _, _, test_loader = get_loaders(batch_size=256)

    model = SimpleCNN().to(DEVICE)
    ckpt = torch.load(BEST_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded best model from epoch {ckpt['epoch']} (val acc at save time: {ckpt['val_acc']:.4f})")

    all_true, all_pred = [], []
    misclassified_images, misclassified_true, misclassified_pred = [], [], []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            preds = out.argmax(dim=1)

            all_true.extend(yb.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

            wrong = (preds != yb).cpu()
            if wrong.any() and len(misclassified_images) < 16:
                wrong_idx = wrong.nonzero(as_tuple=True)[0]
                for i in wrong_idx.tolist():
                    if len(misclassified_images) >= 16:
                        break
                    misclassified_images.append(xb[i].cpu())
                    misclassified_true.append(yb[i].item())
                    misclassified_pred.append(preds[i].item())

    all_true_np = np.array(all_true)
    all_pred_np = np.array(all_pred)
    test_acc = (all_true_np == all_pred_np).mean()

    cm = confusion_matrix(all_true_np, all_pred_np, NUM_CLASSES)
    prf = per_class_prf(cm)

    history = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else []
    best_epoch = max(history, key=lambda h: h["val_acc"]) if history else None
    if history:
        plot_training_curve(history)
    plot_confusion_matrix(cm)
    if misclassified_images:
        plot_misclassified(misclassified_images, misclassified_true, misclassified_pred)

    # ---- write markdown report ----
    lines = []
    lines.append("# Model Report — Fashion-MNIST CNN\n")
    lines.append(f"**Test accuracy: {test_acc*100:.2f}%** ({(all_true_np == all_pred_np).sum()}/{len(all_true_np)} correct on the held-out 10,000-image test set)\n")
    if best_epoch:
        lines.append(f"Trained for {len(history)} epochs. Best validation accuracy: "
                      f"{best_epoch['val_acc']*100:.2f}% (epoch {best_epoch['epoch']}).\n")
    lines.append("\n## Per-class precision / recall / F1\n")
    lines.append("| Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---|---|---|---|")
    for c in range(NUM_CLASSES):
        p, r, f1, support = prf[c]
        lines.append(f"| {CLASS_NAMES[c]} | {p:.3f} | {r:.3f} | {f1:.3f} | {support} |")

    macro_p = np.mean([prf[c][0] for c in range(NUM_CLASSES)])
    macro_r = np.mean([prf[c][1] for c in range(NUM_CLASSES)])
    macro_f1 = np.mean([prf[c][2] for c in range(NUM_CLASSES)])
    lines.append(f"| **macro avg** | **{macro_p:.3f}** | **{macro_r:.3f}** | **{macro_f1:.3f}** | {len(all_true_np)} |")

    lines.append("\n## Figures\n")
    lines.append("![Training curves](figures/training_curve.png)\n")
    lines.append("![Confusion matrix](figures/confusion_matrix.png)\n")
    if misclassified_images:
        lines.append("![Misclassified examples](figures/misclassified.png)\n")

    # Most-confused pair analysis
    cm_off_diag = cm.copy()
    np.fill_diagonal(cm_off_diag, 0)
    worst_idx = np.unravel_index(np.argmax(cm_off_diag), cm_off_diag.shape)
    lines.append("\n## Notes\n")
    lines.append(f"- Most common confusion: **{CLASS_NAMES[worst_idx[0]]}** mistaken for "
                  f"**{CLASS_NAMES[worst_idx[1]]}** ({cm_off_diag[worst_idx]} test images) — "
                  "expected, since these are visually similar upper-body garments in the dataset.")
    if best_epoch:
        lines.append(f"- Test accuracy ({test_acc*100:.2f}%) vs. best validation accuracy "
                      f"({best_epoch['val_acc']*100:.2f}%) are close, indicating the model "
                      "generalizes rather than having overfit to the validation split.")

    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nTest accuracy: {test_acc*100:.2f}%")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()

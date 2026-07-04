# Fashion-MNIST Image Classifier (PyTorch CNN)

A convolutional neural network, built with **PyTorch**, that classifies grayscale
images of clothing into 10 categories (T-shirt, trouser, pullover, dress, coat,
sandal, shirt, sneaker, bag, ankle boot) — the Fashion-MNIST benchmark.

This project exists to prove framework fluency: earlier ML work in this
portfolio is either a neural net built from scratch with raw NumPy
([neural-net-from-scratch](https://github.com/ujjwalbhatiaa/neural-net-from-scratch))
or classical scikit-learn models on tabular data
([bike-demand-forecast](https://github.com/ujjwalbhatiaa/bike-demand-forecast)).
This one uses a real deep learning framework end-to-end — `nn.Module`,
`Conv2d`/`BatchNorm2d`/`Dropout`, data augmentation via `torchvision.transforms`,
and a proper `DataLoader` training loop.

## Results

**Test accuracy: 90.38%** on the 10,000-image held-out test set (never touched
until final evaluation). Trained for 15 epochs; best validation accuracy 91.00%
(epoch 13).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| T-shirt/top | 0.836 | 0.883 | 0.859 |
| Trouser | 0.997 | 0.968 | 0.982 |
| Pullover | 0.843 | 0.886 | 0.864 |
| Dress | 0.874 | 0.921 | 0.897 |
| Coat | 0.826 | 0.872 | 0.848 |
| Sandal | 0.981 | 0.970 | 0.975 |
| Shirt | 0.788 | 0.644 | 0.709 |
| Sneaker | 0.938 | 0.976 | 0.956 |
| Bag | 0.989 | 0.967 | 0.978 |
| Ankle boot | 0.964 | 0.951 | 0.957 |
| **macro avg** | **0.903** | **0.904** | **0.903** |

Full report with figures: [`reports/MODEL-REPORT.md`](reports/MODEL-REPORT.md).

### Training curves
![Training curves](reports/figures/training_curve.png)

Train accuracy climbs past validation accuracy after ~epoch 8 — mild overfitting,
expected for a model this size on 54k images without heavier regularization. Val
loss/accuracy plateau rather than degrade, so the checkpoint saved (epoch 13,
by best validation accuracy) is a reasonable stopping point.

### Confusion matrix (test set)
![Confusion matrix](reports/figures/confusion_matrix.png)

### What the model gets wrong
![Misclassified examples](reports/figures/misclassified.png)

The single biggest confusion is **Shirt → T-shirt/top** (137 of the model's test
mistakes). Looking at the misclassified panel, this isn't a bug — collared
shirts, pullovers, and coats genuinely look alike at 28×28 grayscale resolution,
and several of the "wrong" predictions above are honestly ambiguous even to a
human eye. Trouser/Sandal/Bag/Ankle-boot classes all score >95% F1, since those
categories have distinct silhouettes.

## Architecture

```
Input (1, 28, 28)
  -> Conv2d(1->32, 3x3) -> BatchNorm -> ReLU -> MaxPool(2)   [32, 14, 14]
  -> Conv2d(32->64, 3x3) -> BatchNorm -> ReLU -> MaxPool(2)  [64, 7, 7]
  -> Flatten -> Linear(3136->128) -> ReLU -> Dropout(0.3) -> Linear(128->10)
```
~421K trainable parameters. See [`model.py`](model.py).

## Methodology

- **Split:** 54,000 train / 6,000 validation (both carved from the official
  60k training set) / 10,000 official test (held out entirely until final
  evaluation — never used for model selection or tuning).
- **Augmentation (train only):** random crop (28×28, padding=2) + random
  horizontal flip. Flipping is valid here because clothing items are visually
  left-right symmetric (unlike, say, MNIST digits, where a flipped "3" isn't a
  valid "3"). Validation and test data use normalization only, so the reported
  accuracy reflects real generalization, not augmentation artifacts.
- **Optimizer:** Adam, lr=1e-3, cross-entropy loss, batch size 128, 15 epochs.
- **Checkpointing:** training saves the model+optimizer state after every
  epoch and can resume from where it left off (`train.py` is idempotent/
  resumable — this mattered in practice since training ran across several
  short CPU sessions rather than one long uninterrupted run). The
  best-validation-accuracy checkpoint is kept separately for final evaluation,
  independent of whichever epoch training happened to stop at.

## Project structure

```
image-classifier-cnn/
├── model.py              # SimpleCNN architecture
├── data.py                # dataset loading, train/val/test split, augmentation
├── train.py                # resumable training loop with checkpointing
├── evaluate.py            # test-set metrics, confusion matrix, misclassified panel
├── tests/
│   ├── test_model.py      # 8 tests: shapes, gradients, determinism, architecture
│   └── test_data.py        # 4 tests: split sizes, no train/val leakage, label range
├── checkpoints/
│   └── best_model.pt       # trained weights (tracked in git, ~1.9MB)
├── reports/
│   ├── MODEL-REPORT.md     # generated metrics + figures
│   └── figures/             # training_curve.png, confusion_matrix.png, misclassified.png
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# Train from scratch (or resume if checkpoints/checkpoint.pt exists)
python3 train.py --epochs 15 --max-epochs 15
# Fashion-MNIST downloads automatically to ./data/ on first run (~30MB)

# Evaluate the best checkpoint on the test set + regenerate figures
python3 evaluate.py

# Run the test suite (12 tests, ~2s for model tests + ~15s for data tests
# on first run while Fashion-MNIST downloads)
pytest tests/ -v
```

## Why Fashion-MNIST over CIFAR-10

Both are standard CNN benchmarks. Fashion-MNIST (28×28 grayscale) trains
roughly 5-8x faster per epoch than CIFAR-10 (32×32 RGB, more complex textures
that need a deeper network to do well) on CPU-only hardware, which let this
project run to full convergence (15 epochs, checkpointed and verified end to
end) rather than settling for a partially-trained CIFAR-10 model. The
architecture, training loop, and evaluation methodology here are the same
ones that would scale to CIFAR-10 with a deeper network and a GPU.

## License

MIT — see [LICENSE](LICENSE).

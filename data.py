"""
Data loading for Fashion-MNIST.

Splits:
  - 54,000 train images  (augmented: random crop w/ padding=2 + random horizontal
    flip, then normalized)
  - 6,000  validation images (from the same 60k train pool, held out from
    training, normalization only -- no augmentation, so val numbers reflect
    real generalization, not augmentation noise)
  - 10,000 official test images (never used until final evaluation, normalization
    only)

Why augmentation on Fashion-MNIST specifically: unlike MNIST digits (where a
flipped "3" or "7" is a different/invalid symbol), clothing items are
left-right symmetric in practice (a flipped sneaker is still a sneaker), so a
horizontal flip is a valid, label-preserving augmentation here. Random crop
with small padding simulates minor translation/framing variation.

The train/val split uses a fixed random seed so it is reproducible across
training runs that resume from a checkpoint (important since training happens
across multiple separate process invocations in this environment).
"""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = "./data"
SEED = 42

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Computed once from the Fashion-MNIST training set (mean=0.2860, std=0.3530).
MEAN, STD = 0.2860, 0.3530

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(28, padding=2),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),
])


def get_datasets(data_dir: str = DATA_DIR):
    """Returns (train_ds, val_ds, test_ds). Downloads Fashion-MNIST if needed."""
    # Two views of the same 60k training images: one with augmentation
    # (for the train split) and one without (for the val split), so we
    # split indices once and then reuse them against each transform.
    full_train_aug = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=TRAIN_TRANSFORM
    )
    full_train_eval = datasets.FashionMNIST(
        root=data_dir, train=True, download=False, transform=EVAL_TRANSFORM
    )
    test_ds = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=EVAL_TRANSFORM
    )

    n_total = len(full_train_aug)
    n_val = 6000
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(SEED)
    train_indices, val_indices = random_split(
        range(n_total), [n_train, n_val], generator=generator
    )

    train_ds = torch.utils.data.Subset(full_train_aug, list(train_indices.indices))
    val_ds = torch.utils.data.Subset(full_train_eval, list(val_indices.indices))
    return train_ds, val_ds, test_ds


def get_loaders(data_dir: str = DATA_DIR, batch_size: int = 128, num_workers: int = 0):
    train_ds, val_ds, test_ds = get_datasets(data_dir)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_ds, val_ds, test_ds = get_datasets()
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")
    x, y = train_ds[0]
    print("sample image shape:", x.shape, "label:", CLASS_NAMES[y])

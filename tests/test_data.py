"""
Data-pipeline integrity tests. These download Fashion-MNIST on first run
(cached under ./data/ afterwards, ~30MB) so they're a bit slower than
test_model.py but still finish in seconds after the first download.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import get_datasets, CLASS_NAMES


def test_split_sizes():
    train_ds, val_ds, test_ds = get_datasets()
    assert len(train_ds) == 54_000
    assert len(val_ds) == 6_000
    assert len(test_ds) == 10_000


def test_no_overlap_between_train_and_val():
    """The train/val split comes from the same 60k pool -- make sure the
    underlying indices used for each are disjoint (no leakage)."""
    train_ds, val_ds, _ = get_datasets()
    train_indices = set(train_ds.indices)
    val_indices = set(val_ds.indices)
    assert train_indices.isdisjoint(val_indices)
    assert len(train_indices) + len(val_indices) == 60_000


def test_sample_shape_and_label_range():
    train_ds, _, _ = get_datasets()
    x, y = train_ds[0]
    assert x.shape == (1, 28, 28)
    assert 0 <= y < len(CLASS_NAMES)


def test_ten_class_names():
    assert len(CLASS_NAMES) == 10
    assert len(set(CLASS_NAMES)) == 10  # all unique

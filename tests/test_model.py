"""
Fast sanity tests -- no training required, no dataset download required.
Run with: pytest tests/  (from the project root)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from model import SimpleCNN


def test_output_shape():
    model = SimpleCNN(num_classes=10)
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10)


def test_single_sample():
    model = SimpleCNN(num_classes=10)
    x = torch.randn(1, 1, 28, 28)
    out = model(x)
    assert out.shape == (1, 10)


def test_parameter_count_reasonable():
    model = SimpleCNN()
    n_params = model.num_parameters()
    # architecture is fixed (2 conv blocks + FC 64*7*7->128->10); sanity-check
    # it's in the expected ballpark, not accidentally huge or empty.
    assert 300_000 < n_params < 500_000


def test_gradients_flow():
    """A backward pass should populate gradients on every trainable parameter."""
    model = SimpleCNN()
    x = torch.randn(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])
    criterion = nn.CrossEntropyLoss()

    out = model(x)
    loss = criterion(out, y)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


def test_deterministic_eval_mode():
    """In eval() mode (BatchNorm/Dropout off), the same input should give the
    exact same output on repeated forward passes."""
    model = SimpleCNN()
    model.eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2)


def test_batchnorm_present():
    """Architecture should include BatchNorm for stable CNN training -- this
    guards against someone silently stripping it out in a refactor."""
    model = SimpleCNN()
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert has_bn


def test_dropout_present():
    model = SimpleCNN()
    has_dropout = any(isinstance(m, nn.Dropout) for m in model.modules())
    assert has_dropout


def test_softmax_probabilities_sum_to_one():
    model = SimpleCNN()
    model.eval()
    x = torch.randn(3, 1, 28, 28)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones(3), atol=1e-5)

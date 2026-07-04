"""
CNN architecture for Fashion-MNIST classification.

Small on purpose: 2 conv blocks + a FC head (~421K params). This is meant to be
trainable on CPU in a few minutes while still being a genuine convolutional
network (not a toy MLP-on-flattened-pixels) that demonstrates real framework
usage: nn.Module, Conv2d/BatchNorm/MaxPool composition, Dropout for
regularization, and a clean forward() pass.
"""
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Input:  (N, 1, 28, 28) grayscale image
    Output: (N, 10) class logits

    conv1: 1  -> 32 channels, 3x3, padding=1, BatchNorm, ReLU, MaxPool2d(2)  -> 32x14x14
    conv2: 32 -> 64 channels, 3x3, padding=1, BatchNorm, ReLU, MaxPool2d(2)  -> 64x7x7
    fc:    64*7*7 -> 128 -> 10, with Dropout(0.3) before the final linear layer
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28x28 -> 14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = SimpleCNN()
    dummy = torch.randn(4, 1, 28, 28)
    out = net(dummy)
    print("output shape:", out.shape)
    print("trainable parameters:", net.num_parameters())

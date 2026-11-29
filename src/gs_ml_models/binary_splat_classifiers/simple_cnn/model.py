"""
A CNN that takes an image and predicts one value in [0, 1].
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from gs_ml_models import TORCH_DEVICE


class Net(nn.Module):
    def __init__(self, pool_kernel=2, conv_kernel=3) -> None:
        super().__init__()
        
        padding = conv_kernel // 2
        
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, conv_kernel=conv_kernel, padding=padding),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(pool_kernel),

            nn.Conv2d(16, 32, conv_kernel=conv_kernel, padding=padding),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(pool_kernel),

            nn.Conv2d(32, 64, conv_kernel=conv_kernel, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            # resize image after convolutions automatically
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.head = torch.nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )


    def forward(self, x: Tensor) -> Tensor:
        """
        Input: shape (B, 3, 480, 640), values in [0, 1].
        Output: shape (B,), values in [0, 1].
        """
        x = self.layers(x)
        x = self.head(x)
        return x.squeeze(-1)


class SimpleCNNClassifier:
    """
    Wrapper exposing the API from the README (fit / train / predict / save / load).
    """

    def __init__(
            self,
            conv_kernel=3,
            pool_kernel = 2,
            lr: float = 1e-3,
            epochs: int = 5,
            batch_size: int = 16,
            device=TORCH_DEVICE,
    ) -> None:
        """
        Args:
            conv_kernel: Size of convolutional kernels.
            pool_kernel: Size of max pooling kernels.
            lr: Learning rate of the optimizer.
            epochs: Number of passes over the whole dataset per train() call.
            batch_size: Number of images processed at once.
            device: Device to run on (CPU or CUDA).
        """
        self.conv_kernel = conv_kernel
        self.pool_kernel = pool_kernel
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self._reset()

    def _reset(self) -> None:
        """Create a fresh network (random weights) and a new optimizer for it."""
        self.net = Net(self.pool_kernel, self.conv_kernel).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def fit(self, X, y) -> None:
        """Train from scratch (new weights and a new optimizer).

        Args:
            X: Images, shape (B, 3, 480, 640), values in [0, 1].
            y: Labels, shape (B,), values in [0, 1].
        """
        self._reset()
        self.train(X, y)

    def train(self, X, y) -> None:
        """Continue training without resetting the weights or the optimizer.

        Args:
            X: Images, shape (B, 3, 480, 640), values in [0, 1].
            y: Labels, shape (B,), values in [0, 1].
        """
        dataset = TensorDataset(
            torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.net.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.net(data)
                loss = F.mse_loss(output, target)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * len(data)
            print(f"Epoch {epoch}/{self.epochs}, loss: {total_loss / len(dataset):.4f}")

    def predict(self, X) -> np.ndarray:
        """Predict the one value for each image.

        Args:
            X: Images, shape (B, 3, 480, 640), values in [0, 1].

        Returns:
            NumPy array of shape (B,) with values in [0, 1].
        """
        X = torch.as_tensor(X, dtype=torch.float32)
        self.net.eval()
        outputs = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch = X[i: i + self.batch_size].to(self.device)
                outputs.append(self.net(batch).cpu())
        return torch.cat(outputs).numpy()
    
    def classify(self, X, threshold=0.7):
        """
        Classify images based on their predicted quality scores.

        Args:
            X: Images, shape (B, 3, 480, 640).
            threshold: Minimum score required to accept an image.
        Returns:
            NumPy array of shape (B,) containing binary labels.
        """
        return (self.predict(X) >= threshold).astype(int)

    def save(self, filename) -> None:
        """Save the weights and the settings needed to rebuild the model.

        The saved file can be restored with load().
        """
        torch.save(
            {
                "config": {
                    "conv_kernel": self.conv_kernel,
                    "pool_kernel": self.pool_kernel,
                    "lr": self.lr,
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                },
                "state_dict": self.net.state_dict(),
            },
            filename,
        )

    @classmethod
    def load(cls, filename, device=TORCH_DEVICE) -> "SimpleCNNClassifier":
        """Return a model restored from a file produced by save()."""
        checkpoint = torch.load(filename, map_location=device, weights_only=True)
        model = cls(**checkpoint["config"], device=device)
        model.net.load_state_dict(checkpoint["state_dict"])
        return model
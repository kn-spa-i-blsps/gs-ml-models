"""
A CNN that takes an image and predicts one value in [0, 1].
"""

import numpy as np
import copy
import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from gs_ml_models import TORCH_DEVICE


class Net(nn.Module):
    def __init__(self, pool_kernel=2, conv_kernel=3) -> None:
        super().__init__()

        padding = conv_kernel // 2

        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=conv_kernel, padding=padding),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(pool_kernel),
            nn.Conv2d(16, 32, kernel_size=conv_kernel, padding=padding),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(pool_kernel),
            nn.Conv2d(32, 64, kernel_size=conv_kernel, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # resize image after convolutions automatically
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.head = torch.nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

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
        pool_kernel=2,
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
        self.train_loader(loader)

    def fit_loader(self, loader, validation_loader=None, checkpoint_callback=None) -> None:
        """Train from scratch using batches of images and quality labels."""
        self._reset()
        self.train_loader(loader, validation_loader, checkpoint_callback)

    def train_loader(self, loader, validation_loader=None, checkpoint_callback=None) -> None:
        """Continue training using batches from a reusable data loader."""
        best_loss = float('inf')
        best_state = None
        best_optimizer = None
        best_epoch = None
        best_categories = {}
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            total_loss = 0.0
            count = 0
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.net(data)
                loss = F.mse_loss(output, target)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * len(data)
                count += len(data)
            if count == 0:
                raise ValueError("Training loader yielded no examples")
            message = f"Epoch {epoch}/{self.epochs}, training loss: {total_loss / count:.4f}"
            if validation_loader is not None:
                self.net.eval()
                val_loss, val_count = 0.0, 0
                category_losses = {}
                with torch.no_grad():
                    for batch in validation_loader:
                        data, target = batch[:2]
                        data, target = data.to(self.device), target.to(self.device)
                        losses = F.mse_loss(self.net(data), target, reduction='none')
                        val_loss += losses.sum().item()
                        val_count += len(data)
                        if len(batch) == 3:
                            for category, loss in zip(batch[2], losses.detach().cpu().reshape(-1)):
                                total, count = category_losses.get(category, (0.0, 0))
                                category_losses[category] = (total + loss.item(), count + 1)
                if val_count == 0:
                    raise ValueError('Validation loader yielded no examples')
                val_loss /= val_count
                if not math.isfinite(val_loss):
                    raise ValueError('Validation loss is not finite')
                message += f", validation loss: {val_loss:.4f}"
                for category in ('good', 'bad', 'very_bad'):
                    if category in category_losses:
                        total, category_count = category_losses[category]
                        category_loss = total / category_count
                        message += f", {category}: {category_loss:.4f}"
                        if category_loss < best_categories.get(category, float('inf')):
                            best_categories[category] = category_loss
                            if checkpoint_callback is not None:
                                checkpoint_callback(category, epoch, category_loss)
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch
                    best_state = copy.deepcopy(self.net.state_dict())
                    best_optimizer = copy.deepcopy(self.optimizer.state_dict())
                    if checkpoint_callback is not None:
                        checkpoint_callback('overall', epoch, val_loss)
            print(message, flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
            self.optimizer.load_state_dict(best_optimizer)
            print(f"Best validation loss: {best_loss:.4f} (epoch {best_epoch})", flush=True)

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
                batch = X[i : i + self.batch_size].to(self.device)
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

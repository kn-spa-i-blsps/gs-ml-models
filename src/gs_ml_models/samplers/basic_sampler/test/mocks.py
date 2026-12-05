import numpy as np
import torch

from gs_ml_models.image_adapter import STANDARD_SIZE

class MockGenerator:
    def __init__(
            self, 
            shape = (3, STANDARD_SIZE[0], STANDARD_SIZE[1]),
            as_numpy = False,
            as_uint8 = False
    ):
        self.shape = shape
        self.as_numpy = as_numpy
        self.as_uint8 = as_uint8
        self.next_idx = 0

    def __call__(self):
        idx = self.next_idx
        self.next_idx += 1

        pixel_val = idx % 256 if self.as_uint8 else float(idx % 100) / 100

        if self.as_numpy:
            dtype = np.uint8 if self.as_uint8 else np.float32
            img = np.full(self.shape, pixel_val, dtype=dtype)

        else:
            dtype = torch.uint8 if self.as_uint8 else torch.float32
            img = torch.full(self.shape, pixel_val, dtype=dtype)

        return img, {'id': idx}

class MockClassifier:
    def __init__(self, scores, return_numpy = True, reshape = None):
        self.scores = list(scores)
        self.return_numpy = return_numpy
        self.reshape = reshape
        self.cursor = 0
        self.seen_batches = []

    def predict(self, X):
        self.seen_batches.append((tuple(X.shape), X.dtype, X.device.type))
        batch_len = len(X)

        out = [
            self.scores[(self.cursor + i) % len(self.scores)]
            for i in range(batch_len)
        ]

        self.cursor += batch_len

        arr = np.array(out, dtype=np.float32)
        if self.reshape is not None:
            arr = arr.reshape(self.reshape(batch_len))

        return arr if self.return_numpy else torch.from_numpy(arr)
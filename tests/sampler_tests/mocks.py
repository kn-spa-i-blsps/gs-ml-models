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

class MockGsplatRenderer:
    """Mock renderer compatible with GsplatRenderer/WaterGsplatRenderer"""

    def __init__(
        self,
        means=None,
        world_up=None,
        dataset_cameras=None,
        with_underwater=False,
        water_renderer=None,
    ):
        if means is None:
            means = torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 2.0],
                ],
                dtype=torch.float32,
            )

        self.splats = {"means": means}
        self._world_up = world_up

        if dataset_cameras is not None:
            self.dataset_cameras = dataset_cameras

        self.water_renderer = water_renderer
        self.render_calls = []
        self.underwater_calls = []
        self.grad_enabled_during_render = []

        if with_underwater:
            self.render_underwater = self._render_underwater_impl

    def approximate_world_up(self):
        return self._world_up

    def render(self, c2w, K, width, height, bg_color=(1.0, 0.0, 1.0)):
        self.grad_enabled_during_render.append(torch.is_grad_enabled())
        self.render_calls.append(
            {
                'c2w': c2w,
                'K': K,
                'width': width,
                'height': height,
                'bg_color': bg_color,
            }
        )

        img = torch.zeros((height, width, 3), dtype=torch.float32)
        img[..., 0] = 0.1
        img[..., 1] = 0.5
        img[..., 2] = 0.9

        return img

    def _render_underwater_impl(self, c2w, K, width, height):
        self.grad_enabled_during_render.append(torch.is_grad_enabled())
        self.underwater_calls.append(
            {
                'c2w': c2w,
                'K': K,
                'width': width,
                'height': height,
            }
        )
        return torch.full((height, width, 3), 0.25, dtype=torch.float32)

class MockMinimalRenderer:
    """Mock renderer compatible with the SplatRenderer protocol."""
    def __init__(self):
        self.splats = {
            "means": torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], 
                                  dtype=torch.float32)
        }

    def render(self, c2w, K, width, height, bg_color=(1.0, 0.0, 1.0)):
        return np.zeros((height, width, 3), dtype=np.float32)
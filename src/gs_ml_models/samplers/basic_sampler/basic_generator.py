from gs_ml_models.samplers import sampler_base as base
from gs_ml_models.image_adapter import STANDARD_SIZE

import math
import torch
import numpy as np
from typing import Protocol, Any, Optional

BLACK = (0.0, 0.0, 0.0)

class SplatRenderer(Protocol):
    splats: dict[str, torch.Tensor]
    
    def render(
            self, 
            c2w: Any, 
            K: Any, 
            width: int, 
            height: int, 
            bg_color: tuple[float, float, float] = ...
        ) -> torch.Tensor: ...

def _to_cpu_float32_numpy(data: Any) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().to(device='cpu', dtype=torch.float32).numpy()
    return np.asarray(data, dtype=np.float32)

class BasicGenerator():
    """
    Generates pseudo-random renders from any renderer compatible with
    a GsplatRenderer.
    """

    def _resolve_world_up(self) -> np.ndarray:
        # We check if the renderer provides the approximate_world_up function
        # and if it does, we call it.
        approx_fn = getattr(self.renderer, 'approximate_world_up', None)

        if callable(approx_fn):
            up = approx_fn()
            if up is not None:
                up_arr = _to_cpu_float32_numpy(up)
                norm = float(np.linalg.norm(up_arr))
                if norm > 1e-6:
                    return up_arr / norm
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    @staticmethod
    def _build_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
        focal = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
        return np.array(
            [
                [focal, 0.0, width / 2.0],
                [0.0, focal, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def _look_at_c2w(self, cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        forward = target - cam_pos
        norm_f = float(np.linalg.norm(forward))

        if norm_f < 1e-6:
            forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            forward = forward / norm_f

        right = np.cross(forward, self.world_up)
        if np.linalg.norm(right) < 1e-6:
            fallback = (
                np.array([0.0, 0.0, 1.0], dtype=np.float32)
                if abs(forward[2]) < 0.9
                else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            )
            right = np.cross(forward, fallback)
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = cam_pos

        return c2w

    # Pseudo-randomly set the camera position.
    def _sample_pos(self):
        # Select the target gaussian.
        n_points = min(self.k_target_gaussians, self.means.shape[0])
        indices = self.rng.integers(0, self.means.shape[0], size=n_points)
        target = self.means[indices].mean(axis=0)

        # Set the camera position.
        if self.dataset_cameras is not None:
            # If COLMAP camera positions are available, select one of the
            # positions and add jitter.
            cam_idx = int(self.rng.integers(0, len(self.dataset_cameras)))
            jitter = self.rng.normal(
                0.0, self.camera_jitter_ratio * self.scene_diameter, size=3
            ).astype(np.float32)
            cam_pos = self.dataset_cameras[cam_idx] + jitter
        else:
            direction = self.rng.normal(size=3).astype(np.float32)
            direction /= max(float(np.linalg.norm(direction)), 1e-6)
            distance = (
                self.rng.uniform(self.min_distance_ratio, self.max_distance_ratio)
                * self.scene_diameter
            )
            cam_pos = target + direction * distance

        return self._look_at_c2w(cam_pos, target), target

    def __init__(
            self, 
            renderer: SplatRenderer,
            *,
            height: int = STANDARD_SIZE[0],
            width: int = STANDARD_SIZE[1],
            fov_deg: float = 60.0,
            k_target_gaussians: int = 3,
            min_distance_ratio: float = 0.15,
            max_distance_ratio: float = 0.5,
            camera_jitter_ratio: float = 0.05,
            bg_color: tuple[float, float, float] = BLACK,
            under_water_render: bool = False,
            seed: Optional[int] = None,
    ):

        if width <= 0 or height <= 0:
            raise ValueError(f'Invalid render size ({width} x {height})')

        if fov_deg <= 0.0 or fov_deg >= 180.0:
            raise ValueError(f'fov_deg must be between 0 and 180 '
                             f'({fov_deg} provided)')

        if k_target_gaussians <= 0.0:
            raise ValueError(f'k_target_gaussians must be positive '
                             f'({k_target_gaussians} provided)')

        if min_distance_ratio <= 0.0:
            raise ValueError(f'min_distance_ratio must be positive '
                             f'({min_distance_ratio} provided)')

        if min_distance_ratio > max_distance_ratio:
            raise ValueError('min_distance_ratio must be lower or equal to' 
                             ' max_distance_ratio')

        if camera_jitter_ratio < 0.0:
            raise ValueError('camera_jitter_ratio must be non-negative ('
                             f'{camera_jitter_ratio} provided)')

        self.renderer = renderer
        self.height = height
        self.width = width
        self.fov_deg = fov_deg
        self.k_target_gaussians = k_target_gaussians
        self.min_distance_ratio = min_distance_ratio
        self.max_distance_ratio = max_distance_ratio
        self.camera_jitter_ratio = camera_jitter_ratio
        self.bg_color = bg_color
        self.under_water_render = under_water_render
        self.rng = np.random.default_rng(seed)

        # We move the splat geometry to the CPU.
        self.means = _to_cpu_float32_numpy(renderer.splats['means'])

        if self.means.shape[0] == 0:
            raise ValueError('No gaussians in renderer')

        self.world_up = self._resolve_world_up()

        bounds = self.means.max(axis=0) - self.means.min(axis=0)
        self.scene_diameter = max(float(np.linalg.norm(bounds)), 1e-3)

        self.K = self._build_intrinsics(self.width, self.height, self.fov_deg)

        # Get the COLMAP camera positions, if available.
        cams = getattr(renderer, 'dataset_cameras', None)
        self.dataset_cameras = (
            _to_cpu_float32_numpy(cams)
            if cams is not None and len(cams) > 0
            else None
        )

    def __call__(self) -> tuple[base.Image, base.Metadata]:
        c2w, target = self._sample_pos()

        with torch.no_grad():
            if (
                self.under_water_render and
                hasattr(self.renderer, 'render_underwater') and
                getattr(self.renderer, 'water_renderer', None) is not None
            ):
                img_hwc = self.renderer.render_underwater(
                    c2w, self.K, self.width, self.height
                )
            else:
                img_hwc = self.renderer.render(
                    c2w, self.K, self.width, self.height, self.bg_color
                )

        # (H, W, 3) -> (3, H, W), because the image generator contract
        # requires as to return an image in the (3, H, W) shape.
        img_chw = (
            torch.as_tensor(img_hwc, dtype=torch.float32).permute(2, 0, 1).contiguous()
        )

        metadata = {'c2w': c2w, 'K': self.K.copy(), 'target': target}

        return img_chw, metadata
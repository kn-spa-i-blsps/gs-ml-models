import pytest
import torch
import math
import numpy as np

from tests.sampler_tests.mocks import MockGsplatRenderer, MockMinimalRenderer
from gs_ml_models.samplers.basic_sampler.basic_generator import BasicGenerator
from gs_ml_models.image_adapter import STANDARD_SIZE

class TestBasicGenerator:
    @pytest.mark.parametrize(
        'kwargs',
        [
            {'width': 0},
            {'height': -10},
            {'fov_deg': 0.0},
            {'fov_deg': 180.0},
            {'fov_deg': -30.0},
            {'k_target_gaussians': 0},
            {'min_distance_ratio': 0.0},
            {'min_distance_ratio': -0.1},
            {'min_distance_ratio': 0.6, 'max_distance_ratio': 0.5},
            {'camera_jitter_ratio': -0.01},
        ],
    )
    def test_invalid_init_params_raise(self, kwargs):
        with pytest.raises(ValueError):
            BasicGenerator(MockGsplatRenderer(), **kwargs)

    def test_empty_gaussians_raises(self):
        renderer = MockGsplatRenderer(means=torch.empty((0, 3), dtype=torch.float32))
        with pytest.raises(ValueError, match='No gaussians'):
            BasicGenerator(renderer)

    def test_intrinsics_matrix(self):
        gen = BasicGenerator(MockGsplatRenderer(), width=640, height=480, fov_deg=90.0)
        expected_focal = 0.5 * 640 / math.tan(math.radians(90.0) / 2.0)  # 320.0
        expected_K = np.array(
            [
                [expected_focal, 0.0, 320.0],
                [0.0, expected_focal, 240.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        assert np.allclose(gen.K, expected_K, atol=1e-5)

    def test_world_up_resolution_and_fallbacks(self):
        gen_custom = BasicGenerator(MockGsplatRenderer(world_up=[0.0, 0.0, 5.0]))
        assert np.allclose(gen_custom.world_up, [0.0, 0.0, 1.0])

        gen_none = BasicGenerator(MockGsplatRenderer(world_up=None))
        assert np.allclose(gen_none.world_up, [0.0, 1.0, 0.0])

        gen_zero = BasicGenerator(MockGsplatRenderer(world_up=[0.0, 0.0, 0.0]))
        assert np.allclose(gen_zero.world_up, [0.0, 1.0, 0.0])

        gen_minimal = BasicGenerator(MockMinimalRenderer())
        assert np.allclose(gen_minimal.world_up, [0.0, 1.0, 0.0])

    @pytest.mark.parametrize(
        'cam_pos,target',
        [
            ([3.0, 1.0, 2.0], [0.0, 0.0, 0.0]),   
            ([0.0, 5.0, 0.0], [0.0, 0.0, 0.0]),   
            ([0.0, -5.0, 0.0], [0.0, 0.0, 0.0]),  
            ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),   
        ],
    )
    def test_look_at_c2w_is_valid_se3(self, cam_pos, target):
        gen = BasicGenerator(MockGsplatRenderer())
        cam_pos_arr = np.array(cam_pos, dtype=np.float32)
        target_arr = np.array(target, dtype=np.float32)
        c2w = gen._look_at_c2w(cam_pos_arr, target_arr)

        assert c2w.shape == (4, 4)
        assert c2w.dtype == np.float32
        assert np.all(np.isfinite(c2w))
        assert np.allclose(c2w[3, :], [0.0, 0.0, 0.0, 1.0])
        assert np.allclose(c2w[:3, 3], cam_pos_arr)

        R = c2w[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5)

        diff = target_arr - cam_pos_arr
        if np.linalg.norm(diff) > 1e-6:
            assert np.allclose(R[:, 2], diff / np.linalg.norm(diff), atol=1e-5)

    def test_call_returns_chw_tensor_metadata_and_uses_no_grad(self):
        renderer = MockGsplatRenderer()
        gen = BasicGenerator(
            renderer, width=32, height=24, bg_color=(0.2, 0.3, 0.4), seed=7
        )

        img, meta = gen()

        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 24, 32)
        assert img.dtype == torch.float32
        assert img.is_contiguous()

        # Verify HWC -> CHW permutation
        assert torch.allclose(img[0], torch.full((24, 32), 0.1))
        assert torch.allclose(img[1], torch.full((24, 32), 0.5))
        assert torch.allclose(img[2], torch.full((24, 32), 0.9))

        assert set(meta.keys()) == {'c2w', 'K', 'target'}
        assert meta['c2w'].shape == (4, 4)
        assert meta['K'].shape == (3, 3)
        assert meta['target'].shape == (3,)
        assert renderer.render_calls[0]['bg_color'] == (0.2, 0.3, 0.4)
        assert renderer.grad_enabled_during_render == [False]

    def test_sphere_sampling_distance_bounds(self):
        renderer = MockGsplatRenderer()
        gen = BasicGenerator(
            renderer, min_distance_ratio=0.2, max_distance_ratio=0.4, seed=123
        )
        min_d = 0.2 * gen.scene_diameter
        max_d = 0.4 * gen.scene_diameter

        for _ in range(30):
            _, meta = gen()
            dist = float(np.linalg.norm(meta['c2w'][:3, 3] - meta['target']))
            assert min_d - 1e-5 <= dist <= max_d + 1e-5

    def test_dataset_cameras_branch_with_zero_jitter(self):
        cams = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
        renderer = MockGsplatRenderer(dataset_cameras=cams)
        gen = BasicGenerator(renderer, camera_jitter_ratio=0.0, seed=42)

        for _ in range(10):
            _, meta = gen()
            cam_pos = meta['c2w'][:3, 3]
            assert any(np.allclose(cam_pos, c) for c in cams)

    def test_empty_dataset_cameras_falls_back_to_sphere(self):
        renderer = MockGsplatRenderer(dataset_cameras=[])
        gen = BasicGenerator(renderer, seed=42)
        assert gen.dataset_cameras is None
        img, _ = gen()
        assert img.shape == (3, *STANDARD_SIZE)

    def test_underwater_render_branch_and_fallback(self):
        # Underwater render method available.
        r_active = MockGsplatRenderer(with_underwater=True, water_renderer=object())
        gen_active = BasicGenerator(
            r_active, width=16, height=12, under_water_render=True
        )
        img, _ = gen_active()
        assert len(r_active.underwater_calls) == 1
        assert len(r_active.render_calls) == 0
        assert torch.allclose(img, torch.full((3, 12, 16), 0.25))

        # Fallback to the standard renderer when no water_renderer available.
        r_missing = MockGsplatRenderer(with_underwater=True, water_renderer=None)
        gen_fallback = BasicGenerator(
            r_missing, width=16, height=12, under_water_render=True
        )
        gen_fallback()
        assert len(r_missing.underwater_calls) == 0
        assert len(r_missing.render_calls) == 1
        assert r_missing.render_calls[0]['bg_color'] == (0.0, 0.0, 0.0)

    def test_seed_reproducibility(self):
        gen1 = BasicGenerator(MockGsplatRenderer(), width=16, height=12, seed=99)
        gen2 = BasicGenerator(MockGsplatRenderer(), width=16, height=12, seed=99)

        for _ in range(5):
            _, m1 = gen1()
            _, m2 = gen2()
            assert np.allclose(m1['c2w'], m2['c2w'])
            assert np.allclose(m1['target'], m2['target'])

    def test_single_point_scene_and_large_k_target_gaussians(self):
        renderer = MockGsplatRenderer(
            means=torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
        )
        gen = BasicGenerator(
            renderer, width=16, height=12, k_target_gaussians=10, seed=1
        )
        assert gen.scene_diameter == pytest.approx(1e-3)
        img, meta = gen()
        assert img.shape == (3, 12, 16)
        assert np.all(np.isfinite(meta['c2w']))
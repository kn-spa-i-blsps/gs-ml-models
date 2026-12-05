import pytest
import numpy as np
import torch

from gs_ml_models.image_adapter import STANDARD_SIZE
from gs_ml_models.samplers.basic_sampler.basic_sampler import BasicSampler
from gs_ml_models.samplers.basic_sampler.test.mocks import MockGenerator, MockClassifier

class TestBasicSampler:
    @pytest.mark.parametrize('bad_batch_size', [0, -1])
    def test_invalid_batch_size(self, bad_batch_size):
        with pytest.raises(ValueError):
            BasicSampler(
                MockGenerator(), 
                MockClassifier([0.0]), 
                batch_size=bad_batch_size
            )

    def test_invalid_sample_arguments_raise(self):
        sampler = BasicSampler(MockGenerator(), MockClassifier([1.0]))
        with pytest.raises(ValueError):
            sampler.sample(-1)
        with pytest.raises(ValueError):
            sampler.sample(5, max_attempts=0)
        with pytest.raises(ValueError):
            sampler.sample(5, max_attempts=-3)

    def test_filters_by_threshold_and_preserves_metadata(self):
        scores = [0.2, 0.5, 0.8, 0.49, 0.9]
        gen = MockGenerator()
        model = MockClassifier(scores)
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=5)

        res = sampler.sample(n=3, keep_rejected=True, max_attempts=5)

        assert len(res.good_images) == 3
        assert len(res.rejected_images) == 2
        assert res.total_generated == 5
        assert res.acceptance_rate == pytest.approx(3 / 5)
        assert [item.metadata['id'] for item in res.good_images] == [1, 2, 4]
        assert [item.metadata['id'] for item in res.rejected_images] == [0, 3]
        assert all(item.is_good is True for item in res.good_images)
        assert all(item.is_good is False for item in res.rejected_images)

    def test_keep_rejected_false_drops_rejected(self):
        gen = MockGenerator()
        model = MockClassifier([0.1, 0.9, 0.2, 0.8])
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=4)

        res = sampler.sample(n=2, keep_rejected=False, max_attempts=4)
        assert len(res.good_images) == 2
        assert res.rejected_images == []
        assert res.total_generated == 4

    def test_stops_when_target_reached(self):
        gen = MockGenerator()
        model = MockClassifier([0.1, 0.9, 0.9, 0.9, 0.9])
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=5)

        res = sampler.sample(n=2, keep_rejected=True)
        assert len(res.good_images) == 2
        assert [item.metadata['id'] for item in res.good_images] == [1, 2]
        assert [item.metadata['id'] for item in res.rejected_images] == [0]
        assert res.total_generated == 3

    def test_respects_max_attempts_and_trims_last_batch(self):
        gen = MockGenerator()
        model = MockClassifier([0.0])
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=4)

        res = sampler.sample(n=5, keep_rejected=True, max_attempts=10)
        assert len(res.good_images) == 0
        assert len(res.rejected_images) == 10
        assert res.total_generated == 10
        assert res.acceptance_rate == 0.0
        
        # The size of the last batch should be 2 instead of 4, due to the
        # sampler reaching max_attempts.
        assert [shape[0] for shape, _, _ in model.seen_batches] == [4, 4, 2]

    def test_accepts_numpy_images_and_torch_column_predictions(self):
        gen = MockGenerator(shape=(3, 240, 320), as_numpy=True, as_uint8=True)
        model = MockClassifier([0.9], return_numpy=False, reshape=lambda b: (b, 1))
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=2)

        res = sampler.sample(n=3)
        assert len(res.good_images) == 3

        for item in res.good_images:
            assert isinstance(item.image, torch.Tensor)
            assert item.image.shape == (3, *STANDARD_SIZE)
            assert item.image.dtype == torch.float32

        assert all(shape[1:] == (3, *STANDARD_SIZE) 
                   for shape, _, _ in model.seen_batches)

    def test_handles_0d_scalar_prediction_for_batch_size_one(self):
        gen = MockGenerator()
        model = MockClassifier([0.8], return_numpy=False, reshape=lambda b: ())
        sampler = BasicSampler(gen, model, threshold=0.5, batch_size=1)

        res = sampler.sample(n=1)
        assert len(res.good_images) == 1

    def test_raises_on_wrong_model_output_shape(self):
        gen = MockGenerator()

        class MultiLabelModel:
            def predict(self, X):
                return np.ones((len(X), 4), dtype=np.float32)

        sampler = BasicSampler(gen, MultiLabelModel(), batch_size=3)
        with pytest.raises(ValueError):
            sampler.sample(n=2)
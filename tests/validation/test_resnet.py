import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gs_ml_models.binary_splat_classifiers.resnet.model import ResNetBinaryClassifier, ResNet50BinaryClassifier
from gs_ml_models.validation.evaluate import load_model


class ResNetTests(unittest.TestCase):
    def test_checkpoint_round_trip_preserves_predictions(self):
        torch.manual_seed(0)
        model = ResNetBinaryClassifier(pretrained=False, device='cpu', image_size=(64, 64), epochs=1, batch_size=2)
        images = torch.rand(2, 3, 64, 64)
        expected = model.predict(images)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            model.save(path)
            restored = load_model('resnet18', path, {'device': 'cpu'})
            np.testing.assert_allclose(restored.predict(images), expected, atol=1e-6)

    def test_resnet50_checkpoint_round_trip_preserves_predictions(self):
        model = ResNet50BinaryClassifier(pretrained=False, device='cpu', image_size=(64, 64))
        images = torch.rand(1, 3, 64, 64)
        expected = model.predict(images)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            model.save(path)
            restored = load_model('resnet50', path, {'device': 'cpu'})
            np.testing.assert_allclose(restored.predict(images), expected, atol=1e-6)

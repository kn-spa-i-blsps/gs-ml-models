import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from gs_ml_models.load_data import BinaryTrainingAugmentation, load_fair_binary_batches


class FairLoaderTests(unittest.TestCase):
    def test_horizontal_and_vertical_flips_preserve_pixels_and_range(self):
        image = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4) / 23
        # Flip both axes, choose a full-size crop, and disable noise.
        with patch('torch.rand', side_effect=[torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0)]), \
             patch('torch.randn_like', return_value=torch.zeros_like(image)):
            augmented = BinaryTrainingAugmentation()(image)
        torch.testing.assert_close(augmented, image.flip((-1, -2)))

    def test_weights_labels_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [('a', '0.png', 0), ('a', '1.png', 0), ('a', '2.png', 1),
                    ('a', '3.png', 0.5), ('b', '0.png', 0), ('b', '1.png', 1)]
            for scene, name, _ in rows:
                (root / scene).mkdir(exist_ok=True)
                Image.new('RGB', (640, 480), (255, 0, 0)).save(root / scene / name)
            labels = root / 'labels.csv'
            pd.DataFrame(rows, columns=['set', 'id', 'label']).to_csv(labels, index=False)
            def make():
                return load_fair_binary_batches(labels, root, label_column='label', batch_size=2,
                                                samples_per_epoch=12, seed=7)
            loader = make()
            weights = loader.sampler.weights
            self.assertTrue(torch.allclose(weights, torch.tensor([1/6, 1/6, 1/3, 1/3, 1/2, 1/2], dtype=torch.double)))
            self.assertEqual(list(loader.sampler), list(make().sampler))
            images, values = next(iter(make()))
            self.assertEqual(images.shape, (2, 3, 480, 640))
            self.assertEqual(images.dtype, torch.float32)
            self.assertTrue(torch.all(images[:, 0] == 1))
            self.assertTrue(set(values.tolist()) <= {0, 0.5, 1})
            # Ambiguous labels are preserved rather than mapped to a binary class.
            self.assertEqual(loader.dataset[3][1].item(), 0.5)

    def test_rejects_invalid_labels_and_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / 'labels.csv'
            pd.DataFrame([('a', 'x.png', 0.2)], columns=['set', 'id', 'label']).to_csv(labels, index=False)
            with self.assertRaisesRegex(ValueError, '0, 0.5, or 1'):
                load_fair_binary_batches(labels, tmp, label_column='label')
            with self.assertRaisesRegex(ValueError, 'Scenes absent'):
                load_fair_binary_batches(labels, tmp, label_column='label', scenes=['missing'])

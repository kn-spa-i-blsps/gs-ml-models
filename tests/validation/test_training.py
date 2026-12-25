import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import torch

from PIL import Image

from gs_ml_models.binary_splat_classifiers.simple_cnn.model import SimpleCNNClassifier


class TrainCLITest(unittest.TestCase):
    def test_cnn_trains_with_fair_loader_and_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / 'images' / 'scene'
            scene.mkdir(parents=True)
            Image.new('RGB', (640, 480), (20, 30, 40)).save(scene / 'image.png')
            labels = root / 'labels.csv'
            labels.write_text('set,id,quality\nscene,image.png,0.5\n')
            validation = root / 'validation'
            for category in ('good', 'bad', 'very_bad'):
                folder = validation / category / 'scene'
                folder.mkdir(parents=True)
                Image.new('RGB', (32, 24)).save(folder / 'image.png')
            checkpoint = root / 'cnn.pt'
            cmd = [sys.executable, '-m', 'gs_ml_models.train', '--model', 'simple-cnn', '--device', 'cpu',
                   '--scenes', 'scene', '--labels', str(labels), '--label-column', 'quality', '--images', str(root / 'images'),
                   '--output', str(checkpoint), '--samples-per-epoch', '1', '--validation-data', str(validation),
                   '--model-kwargs', '{"epochs":1,"batch_size":1}']
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            model = SimpleCNNClassifier.load(checkpoint, device='cpu')
            self.assertEqual(model.epochs, 1)
            for category in ('good', 'bad', 'very_bad'):
                path = root / f'cnn.{category}.pt'
                self.assertTrue(path.is_file())
                SimpleCNNClassifier.load(path, device='cpu')

    def test_best_validation_epoch_restored(self):
        model = SimpleCNNClassifier(device='cpu', epochs=3)
        model.net = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Sigmoid())
        torch.nn.init.zeros_(model.net[0].weight)
        torch.nn.init.zeros_(model.net[0].bias)
        model.optimizer = torch.optim.SGD(model.net.parameters(), lr=1)
        train = [(torch.ones(1, 1), torch.ones(1, 1))]
        val = [(torch.ones(1, 1), torch.zeros(1, 1))]
        model.train_loader(train, val)
        # Training pushes predictions up each epoch, so epoch 1 is best on zeros.
        self.assertAlmostEqual(model.net(torch.ones(1, 1)).item(), torch.sigmoid(torch.tensor(0.5)).item(), places=6)

    def test_category_checkpoints_follow_each_category_loss(self):
        model = SimpleCNNClassifier(device='cpu', epochs=3)
        model.net = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Sigmoid())
        torch.nn.init.zeros_(model.net[0].weight)
        torch.nn.init.zeros_(model.net[0].bias)
        model.optimizer = torch.optim.SGD(model.net.parameters(), lr=1)
        train = [(torch.ones(1, 1), torch.ones(1, 1))]
        val = [(torch.ones(3, 1), torch.tensor([[1.0], [0.0], [0.0]]), ['good', 'bad', 'very_bad'])]
        saved = {}
        model.train_loader(train, val, lambda category, epoch, loss: saved.update({category: (epoch, loss)}))
        self.assertEqual(saved['good'][0], 3)
        self.assertEqual(saved['bad'][0], 1)
        self.assertEqual(saved['very_bad'][0], 1)
        self.assertEqual(saved['overall'][0], 1)


import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gs_ml_models.validation.evaluate import discover, evaluate, summarize, render_report, load_model, apply_threshold


class Model:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, batch):
        return np.asarray(self.scores[:len(batch)])


class LoadableModel(Model):
    @classmethod
    def load(cls, checkpoint, value=0.0):
        instance = cls([value])
        instance.checkpoint = checkpoint
        return instance


class EvaluationTests(unittest.TestCase):
    def test_dynamic_model_load(self):
        model = load_model('tests.validation.test_evaluate:LoadableModel', 'weights', {'value': 0.8})
        self.assertEqual(model.checkpoint, 'weights')
        self.assertEqual(model.predict([0])[0], 0.8)
        with self.assertRaises(ValueError):
            load_model('invalid', 'weights', {})

    def test_binary_categories_and_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category in ('good', 'bad', 'very_bad'):
                folder = root / category / 'scene'
                folder.mkdir(parents=True)
                Image.new('RGB', (12, 8)).save(folder / 'image.png')
            rows = evaluate(Model([0.9, 0.8, 0.2]), discover(root), 0.5, 3, 'crop')
            result = summarize(rows)
            self.assertEqual(result['good_rejected'], 0)
            self.assertEqual(result['bad_accepted'], 1)
            self.assertEqual(result['false_positive_rate'], 0.5)
            self.assertEqual(result['false_negative_rate'], 0)
            self.assertEqual(result['accuracy'], 2 / 3)
            self.assertEqual(result['categories']['bad']['accuracy'], 0)
            self.assertEqual(result['categories']['very_bad']['accuracy'], 1)
            self.assertEqual(result['categories']['very_bad']['accepted'], 0)
            self.assertEqual(summarize(apply_threshold(rows, 0.85))['bad_accepted'], 0)
            self.assertEqual(summarize(apply_threshold(rows, 0.25))['bad_accepted'], 1)
            self.assertEqual({row['scene'] for row in rows}, {'scene'})
            report = render_report({'config': {'model': 'simple-cnn', 'checkpoint': 'model.pt', 'threshold': 0.5, 'resize': 'crop'}, 'decision_rule': 'quality >= threshold', 'aggregate': result, 'scenes': {'scene': result}})
            self.assertIn('| scene | 100.0% (1/1) | 0.0% (0/1) | 100.0% (1/1) |', report)
            self.assertIn('False positive rate: 50.0%', report)
            self.assertIn('Bad acceptance rate: 100.0% (1/1 accepted)', report)
            self.assertIn('Very bad acceptance rate: 0.0% (0/1 accepted)', report)

    def test_rejects_non_binary_scores_and_missing_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.png'
            Image.new('RGB', (12, 8)).save(path)
            with self.assertRaisesRegex(ValueError, 'shape'):
                evaluate(Model([[0.1, 0.5, 0.1, 0.1]]), [(path, 'bad', 's')], 0.5, 1, 'stretch')
            rows = evaluate(Model([0.1]), [(path, 'bad', 's')], 0.5, 1, 'stretch')
            self.assertFalse(rows[0]['predicted_good'])
            self.assertIsNone(summarize(rows)['good_rejection_rate'])
            self.assertIsNone(summarize(rows)['false_negative_rate'])
            self.assertEqual(summarize(rows)['bad_acceptance_rate'], 0)


if __name__ == '__main__':
    unittest.main()

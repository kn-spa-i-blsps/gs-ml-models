"""Evaluate quality classifiers on category/scene/image validation folders."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gs_ml_models.image_adapter import to_standard_size

CATEGORIES = ("good", "bad", "very_bad")
MODEL_CLASSES = {
    "simple-cnn": ("gs_ml_models.binary_splat_classifiers.simple_cnn.model", "SimpleCNNClassifier"),
    "resnet18": ("gs_ml_models.binary_splat_classifiers.resnet.model", "ResNetBinaryClassifier"),
    "resnet50": ("gs_ml_models.binary_splat_classifiers.resnet.model", "ResNet50BinaryClassifier"),
}


def load_model(model_path, checkpoint, load_kwargs):
    """Load a class exposing load(checkpoint, **kwargs) and predict(batch)."""
    if model_path in MODEL_CLASSES:
        module, name = MODEL_CLASSES[model_path]
    else:
        module, separator, name = model_path.partition(':')
        if not separator or not module or not name:
            raise ValueError('Model must be a known alias or module:ClassName')
    cls = getattr(importlib.import_module(module), name)
    model = cls.load(checkpoint, **load_kwargs)
    if not callable(getattr(model, 'predict', None)):
        raise TypeError(f'{model_path} did not load a model with a predict method')
    return model


def discover(root):
    root = Path(root)
    missing = [category for category in CATEGORIES if not (root / category).is_dir()]
    if missing:
        raise ValueError(f"Missing category directories in {root}: {', '.join(missing)}")
    items = [(p, category, p.parent.name) for category in CATEGORIES
             for p in sorted((root / category).glob('*/*'))
             if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
    if not items:
        raise ValueError(f"No images found in {root}")
    return items


def evaluate(model, items, threshold, batch_size, resize_mode):
    records = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        images = []
        for path, _, _ in chunk:
            with Image.open(path) as image:
                x = torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1)
            images.append(to_standard_size(x, mode=resize_mode, to_float=True))
        scores = model.predict(torch.stack(images))
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()
        scores = np.asarray(scores)
        expected = (len(chunk),)
        if scores.shape != expected or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f"Expected finite scores in [0, 1] with shape {expected}, got {scores.shape}")
        for (path, category, scene), score in zip(chunk, scores):
            good = bool(score >= threshold)
            row = {'path': str(path), 'scene': scene, 'category': category,
                   'expected_good': category == 'good', 'predicted_good': good}
            row['quality_score'] = float(score)
            records.append(row)
    return records


def summarize(rows):
    good = [r for r in rows if r['expected_good']]
    bad = [r for r in rows if not r['expected_good']]
    accepted_good = sum(r['predicted_good'] for r in good)
    accepted_bad = sum(r['predicted_good'] for r in bad)
    return {'count': len(rows), 'good': len(good), 'bad_and_very_bad': len(bad),
            'good_accepted': accepted_good, 'good_rejected': len(good) - accepted_good,
            'bad_accepted': accepted_bad, 'bad_rejected': len(bad) - accepted_bad,
            'accuracy': sum(r['expected_good'] == r['predicted_good'] for r in rows) / len(rows) if rows else None,
            'false_positive_rate': accepted_bad / len(bad) if bad else None,
            'false_negative_rate': (len(good) - accepted_good) / len(good) if good else None,
            'good_rejection_rate': (len(good) - accepted_good) / len(good) if good else None,
            'bad_acceptance_rate': accepted_bad / len(bad) if bad else None,
            'categories': {c: {'count': len(group), 'accepted': sum(r['predicted_good'] for r in group),
                               'correct': sum(r['expected_good'] == r['predicted_good'] for r in group),
                               'accuracy': sum(r['expected_good'] == r['predicted_good'] for r in group) / len(group) if group else None,
                               'acceptance_rate': sum(r['predicted_good'] for r in group) / len(group) if group else None}
                           for c in CATEGORIES for group in [[r for r in rows if r['category'] == c]]}}


def apply_threshold(rows, threshold):
    """Apply a decision threshold to already computed predictions."""
    result = []
    for row in rows:
        good = row['quality_score'] >= threshold
        result.append({**row, 'predicted_good': good})
    return result


def render_report(report):
    def percent(value):
        return 'N/A' if value is None else f'{value:.1%}'

    aggregate = report['aggregate']
    config = report['config']
    lines = [
        '# Validation report', '',
        f"Model: `{config['model']}`; checkpoint: `{config['checkpoint']}`; "
        f"threshold: {config['threshold']}; resize: `{config['resize']}`.",
        f"Decision rule: {report['decision_rule']}.", '',
        'Positive means a good (accepted) image. Bad and very bad are negative.', '',
        f"- Overall accuracy: {percent(aggregate['accuracy'])} ({aggregate['count']} images)",
        f"- False positive rate: {percent(aggregate['false_positive_rate'])} "
        f"({aggregate['bad_accepted']}/{aggregate['bad_and_very_bad']} bad or very bad images accepted)",
        *[f"- {label} acceptance rate: {percent(aggregate['categories'][category]['acceptance_rate'])} "
          f"({aggregate['categories'][category]['accepted']}/{aggregate['categories'][category]['count']} accepted)"
          for category, label in (('bad', 'Bad'), ('very_bad', 'Very bad'))],
        f"- False negative rate: {percent(aggregate['false_negative_rate'])} "
        f"({aggregate['good_rejected']}/{aggregate['good']} good images rejected)", '',
        '## Accuracy by scene and category', '',
        '| Scene | Very bad | Bad | Good |',
        '| --- | ---: | ---: | ---: |',
    ]
    for scene, summary in report['scenes'].items():
        cells = []
        for category in ('very_bad', 'bad', 'good'):
            data = summary['categories'][category]
            cells.append(f"{percent(data['accuracy'])} ({data['correct']}/{data['count']})" if data['count'] else 'N/A (0)')
        lines.append(f"| {scene.replace('|', chr(92) + '|')} | {' | '.join(cells)} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Model alias or import path module:ClassName')
    parser.add_argument('--load-kwargs', default='{}', help='JSON object passed as keyword arguments to load()')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint created by its save() method')
    parser.add_argument('--data', default='data/validation_set')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--threshold', type=float, nargs='+', required=True, help='One or more minimum quality scores for acceptance')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--resize', choices=('crop', 'pad', 'stretch'), default='crop')
    parser.add_argument('--device', default=None, help='Device passed to load(); built-in models default to cpu')
    args = parser.parse_args()
    if any(not 0 <= threshold <= 1 for threshold in args.threshold) or args.batch_size < 1:
        parser.error('thresholds must be in [0, 1] and batch size must be positive')
    if len(set(args.threshold)) != len(args.threshold):
        parser.error('thresholds must be distinct')
    try:
        load_kwargs = json.loads(args.load_kwargs)
    except json.JSONDecodeError as exc:
        parser.error(f'invalid --load-kwargs JSON: {exc}')
    if not isinstance(load_kwargs, dict):
        parser.error('--load-kwargs must be a JSON object')
    if args.device is not None:
        if 'device' in load_kwargs:
            parser.error('specify device only once')
        load_kwargs['device'] = args.device
    elif args.model in MODEL_CLASSES:
        load_kwargs.setdefault('device', 'cpu')
    model = load_model(args.model, args.checkpoint, load_kwargs)
    items = discover(args.data)
    rows = evaluate(model, items, args.threshold[0], args.batch_size, args.resize)
    scenes = sorted({r['scene'] for r in rows})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    comparison = []
    for threshold in args.threshold:
        threshold_rows = apply_threshold(rows, threshold)
        config = {**vars(args), 'threshold': threshold, 'load_kwargs': load_kwargs}
        report = {'config': config, 'decision_rule': 'quality >= threshold',
                  'aggregate': summarize(threshold_rows), 'scenes': {scene: summarize([r for r in threshold_rows if r['scene'] == scene]) for scene in scenes}}
        comparison.append({'threshold': threshold, **{key: report['aggregate'][key] for key in ('accuracy', 'false_positive_rate', 'false_negative_rate')},
                           'bad_acceptance_rate': report['aggregate']['categories']['bad']['acceptance_rate'],
                           'very_bad_acceptance_rate': report['aggregate']['categories']['very_bad']['acceptance_rate']})
        destination = out if len(args.threshold) == 1 else out / f'threshold_{threshold}'
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        (destination / 'report.md').write_text(render_report(report))
        with (destination / 'predictions.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=threshold_rows[0].keys())
            writer.writeheader()
            writer.writerows(threshold_rows)
    if len(comparison) > 1:
        with (out / 'threshold_comparison.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=comparison[0].keys())
            writer.writeheader()
            writer.writerows(comparison)
    print(f"Evaluated {len(rows)} images across {len(scenes)} scenes; results written to {out}")


if __name__ == '__main__':
    main()

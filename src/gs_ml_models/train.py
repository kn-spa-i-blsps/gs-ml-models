"""Train one classifier on explicitly selected scenes and save it."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from gs_ml_models.load_data import load_fair_binary_batches, load_binary_validation_batches

MODELS = {
    'simple-mlp': ('gs_ml_models.splat_classifiers.simple_mlp.model', 'SimpleMLPClassifier', 'defects'),
    'dinov2': ('gs_ml_models.splat_classifiers.dinov2_mlp.model', 'DinoV2DefectClassifier', 'defects'),
    'xgboost': ('gs_ml_models.splat_classifiers.xgboost_baseline.model', 'XGBoostDefectClassifier', 'defects'),
    'simple-cnn': ('gs_ml_models.binary_splat_classifiers.simple_cnn.model', 'SimpleCNNClassifier', 'quality'),
    'resnet18': ('gs_ml_models.binary_splat_classifiers.resnet.model', 'ResNetBinaryClassifier', 'quality'),
    'resnet50': ('gs_ml_models.binary_splat_classifiers.resnet.model', 'ResNet50BinaryClassifier', 'quality'),
}
DEFECT_LABELS = ['edge_fraction', 'visgauss_fraction', 'blur_fraction', 'unreal_fraction']


def load_training_data(labels, image_dir, scenes, columns):
    df = pd.read_csv(labels)
    required = {'set', 'id', *columns}
    if missing := required - set(df.columns):
        raise ValueError(f'Missing CSV columns: {sorted(missing)}')
    missing_scenes = set(scenes) - set(df['set'])
    if missing_scenes:
        raise ValueError(f'Scenes absent from labels: {sorted(missing_scenes)}')
    df = df[df['set'].isin(scenes)].copy()
    if df.duplicated(['set', 'id']).any():
        raise ValueError('Duplicate (set, id) rows in selected labels')
    y = df[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError('Labels must be finite values in [0, 1]')
    X = np.empty((len(df), 3, 480, 640), dtype=np.float32)
    for i, (scene, name) in enumerate(zip(df['set'], df['id'])):
        path = Path(image_dir) / scene / name
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB'), dtype=np.float32)
        if pixels.shape != (480, 640, 3):
            raise ValueError(f'{path}: expected 640x480 RGB image, got {pixels.shape}')
        X[i] = pixels.transpose(2, 0, 1) / 255.0
    return X, y[:, 0] if len(columns) == 1 else y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--scenes', nargs='+', required=True, help='Training scene names, separated by spaces')
    parser.add_argument('--output', required=True, help='New checkpoint path')
    parser.add_argument('--labels', help='CSV path (defaults to data/splatdata.csv or data/binary_labels.csv)')
    parser.add_argument('--images', default='data/classification_data')
    parser.add_argument('--label-column', default='training_suitable', help='Binary quality label column')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--model-kwargs', default='{}', help='JSON object of model constructor arguments')
    parser.add_argument('--samples-per-epoch', type=int, help='Number of fair draws per epoch for binary models')
    parser.add_argument('--num-workers', type=int, default=0, help='Image loading workers for binary models')
    parser.add_argument('--validation-data', default='data/validation_set', help='Validation folder for binary model selection')
    parser.add_argument('--augment', action='store_true', help='Apply flips, mild zoom and noise to binary training images')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error(f'output already exists: {output}')
    category_outputs = {category: output.with_name(f'{output.stem}.{category}{output.suffix}')
                        for category in ('good', 'bad', 'very_bad')}
    try:
        kwargs = json.loads(args.model_kwargs)
    except json.JSONDecodeError as exc:
        parser.error(f'invalid --model-kwargs JSON: {exc}')
    if not isinstance(kwargs, dict):
        parser.error('--model-kwargs must be a JSON object')
    module, name, kind = MODELS[args.model]
    if kind == 'quality':
        existing = [path for path in category_outputs.values() if path.exists()]
        if existing:
            parser.error(f'checkpoint already exists: {existing[0]}')
    if args.model != 'xgboost':
        if 'device' in kwargs:
            parser.error('specify device using --device')
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA is unavailable; use --device cpu or check your PyTorch installation')
        kwargs['device'] = args.device
    elif args.device == 'cuda':
        print('XGBoost baseline uses its own CPU configuration; --device applies to Torch models.')
    labels = args.labels or ('data/binary_labels.csv' if kind == 'quality' else 'data/splatdata.csv')
    if kind != 'quality' and (args.samples_per_epoch is not None or args.num_workers != 0 or args.augment):
        parser.error('--samples-per-epoch, --num-workers and --augment are supported for binary models only')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.model == 'dinov2':
        kwargs.setdefault('seed', args.seed)
    if args.model == 'xgboost':
        kwargs.setdefault('random_state', args.seed)
    model = getattr(importlib.import_module(module), name)(**kwargs)
    print(f'Loading scenes {args.scenes} from {labels}...')
    if kind == 'quality':
        loader = load_fair_binary_batches(
            labels, args.images, scenes=args.scenes, label_column=args.label_column,
            batch_size=model.batch_size, samples_per_epoch=args.samples_per_epoch,
            seed=args.seed, num_workers=args.num_workers, augment=args.augment,
        )
        print(f'Training one {args.model} model with {len(loader.sampler)} fair samples per epoch.')
        validation = load_binary_validation_batches(args.validation_data, batch_size=model.batch_size, num_workers=args.num_workers)
        present = {category for _, category, _ in validation.dataset.items}
        missing = {'good', 'bad', 'very_bad'} - present
        if missing:
            parser.error(f'validation set has no images for: {", ".join(sorted(missing))}')
        print(f'Validating on {len(validation.dataset)} images after each epoch.')
        output.parent.mkdir(parents=True, exist_ok=True)
        def save_best(category, epoch, loss):
            path = output if category == 'overall' else category_outputs[category]
            model.save(path)
            print(f'Saved best {category} checkpoint: {path} (epoch {epoch}, loss {loss:.4f})', flush=True)

        model.fit_loader(loader, validation, checkpoint_callback=save_best)
    else:
        X, y = load_training_data(labels, args.images, args.scenes, DEFECT_LABELS)
        print(f'Training one {args.model} model on {len(X)} images.')
        model.fit(X, y)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f'Saved checkpoint to {output}')


if __name__ == '__main__':
    main()

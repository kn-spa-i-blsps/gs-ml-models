from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import TORCH_DEVICE


def load_labels_csv(path="data/splatdata.csv") -> pd.DataFrame:
    """Loads the labels file, might potentially do more later so
    it's left as a call to basic pandas right now"""
    df = pd.read_csv(path)
    return df


def load_images_np(path="data/classification_data", verbose=False) -> np.ndarray:
    return np.concatenate(load_images_grouped_np(path, verbose=verbose), axis=0)


def load_images_grouped_np(
    path="data/classification_data", verbose=False
) -> list[np.ndarray]:
    result = []
    for dir in sorted(Path(path).iterdir()):
        if dir.is_dir():
            acc = []
            for img in sorted(dir.iterdir()):
                with Image.open(img) as image:
                    acc.append(
                        np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                    )
            result.append(np.stack(acc).transpose(0, 3, 1, 2))
            if verbose:
                print(f"Loaded {len(acc)} images from directory {dir.name}")
    return result


def load_images_grouped_torch(
    path="data/classification_data", verbose=False, device=TORCH_DEVICE
) -> list[torch.Tensor]:
    data = load_images_grouped_np(path, verbose=verbose)
    result = []
    acc = 0
    total = sum(d.shape[0] for d in data)
    if verbose:
        print("Converting images to tensors...")

    first = True
    for d in data:
        result.append(torch.from_numpy(d).to(device))
        if verbose:
            acc += d.shape[0]
            if first:
                first = False
                print(f"{acc}/{total}")
            else:
                print("\033[1A\033[2K", end="\r")
                print(f"{acc}/{total}")
    return result


def load_images_torch(
    path="data/classification_data", verbose=False, device=TORCH_DEVICE
):
    data = load_images_np(path, verbose=verbose)
    return torch.from_numpy(data).to(device)

# Binary labels API
def load_binary_labels_csv(path="data/binary_labels.csv") -> pd.DataFrame: 
    return load_labels_csv(path)


class BinaryTrainingAugmentation:
    """Apply flips, mild zoom and Gaussian noise to a float RGB image."""

    def __call__(self, image):
        if torch.rand(()) < 0.5:
            image = image.flip(-1)
        if torch.rand(()) < 0.5:
            image = image.flip(-2)
        height, width = image.shape[-2:]
        scale = 0.9 + 0.1 * torch.rand(()).item()
        crop_height, crop_width = round(height * scale), round(width * scale)
        top = torch.randint(height - crop_height + 1, ()).item()
        left = torch.randint(width - crop_width + 1, ()).item()
        image = image[:, top:top + crop_height, left:left + crop_width]
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0), size=(height, width), mode='bilinear',
            align_corners=False, antialias=True,
        ).squeeze(0)
        return (image + 0.01 * torch.randn_like(image)).clamp(0, 1)


class BinaryImageDataset(Dataset):
    """Load labelled images lazily from ``image_dir/<set>/<id>``."""

    def __init__(self, rows: pd.DataFrame, image_dir, label_column, transform=None):
        self.rows = rows.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.label_column = label_column
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = self.image_dir / str(row['set']) / str(row['id'])
        with Image.open(path) as image:
            pixels = np.array(image.convert('RGB'), dtype=np.uint8)
        if pixels.shape != (480, 640, 3):
            raise ValueError(f'{path}: expected an image of size 640x480, got {pixels.shape}')
        image = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(float(row[self.label_column]), dtype=torch.float32)


def load_fair_binary_batches(
    labels_path='data/binary_labels.csv',
    image_dir='data/classification_data',
    *,
    scenes=None,
    label_column='training_suitable',
    batch_size=16,
    samples_per_epoch=None,
    seed=0,
    num_workers=0,
    augment=False,
):
    """Return a DataLoader sampling scenes and their available labels equally.

    Labels must be 0, 0.5, or 1. Sampling is with replacement: each draw
    chooses a scene uniformly, then one of its present label values uniformly,
    then an image in that group uniformly. Consequently balance is in
    expectation, not guaranteed per batch or epoch. An absent label in a scene
    cannot be sampled; global label proportions may therefore be unequal.
    The seed controls a generator that advances across iterations/epochs.
    """
    if batch_size <= 0 or num_workers < 0:
        raise ValueError('batch_size must be positive and num_workers non-negative')
    if not label_column:
        raise ValueError('Specify label_column for the binary quality labels')
    rows = pd.read_csv(labels_path)
    missing = {'set', 'id', label_column} - set(rows.columns)
    if missing:
        raise ValueError(f'Missing CSV columns: {sorted(missing)}')
    if rows[['set', 'id', label_column]].isna().any().any():
        raise ValueError('Scene, image ID, and label must not be missing')
    if scenes is not None:
        scenes = list(scenes)
        missing_scenes = set(scenes) - set(rows['set'])
        if missing_scenes:
            raise ValueError(f'Scenes absent from labels: {sorted(missing_scenes)}')
        rows = rows[rows['set'].isin(scenes)].copy()
    if rows.empty:
        raise ValueError('No images selected')
    if rows.duplicated(['set', 'id']).any():
        raise ValueError('Duplicate (set, id) rows')
    rows[label_column] = pd.to_numeric(rows[label_column], errors='raise')
    if not rows[label_column].isin([0, 0.5, 1]).all():
        raise ValueError('Binary labels must be 0, 0.5, or 1')
    group_size = rows.groupby(['set', label_column])[label_column].transform('size')
    groups_per_scene = rows.groupby('set')[label_column].transform('nunique')
    weights = 1.0 / (group_size * groups_per_scene)
    dataset = BinaryImageDataset(rows, image_dir, label_column, BinaryTrainingAugmentation() if augment else None)
    if samples_per_epoch is None:
        samples_per_epoch = len(dataset)
    if not isinstance(samples_per_epoch, int) or isinstance(samples_per_epoch, bool) or samples_per_epoch <= 0:
        raise ValueError('samples_per_epoch must be a positive integer')
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights.to_numpy(copy=True), samples_per_epoch, replacement=True, generator=generator)
    worker_generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, generator=worker_generator)


class ValidationImageDataset(Dataset):
    """Images in good/bad/very_bad scene folders, with binary targets."""

    def __init__(self, root):
        from .validation.evaluate import discover
        self.items = discover(root)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from .image_adapter import to_standard_size
        path, category, _ = self.items[index]
        with Image.open(path) as image:
            pixels = torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1)
        return to_standard_size(pixels, mode='crop', to_float=True), torch.tensor(float(category == 'good')), category


def load_binary_validation_batches(root='data/validation_set', *, batch_size=16, num_workers=0):
    """Load every validation image once, without resampling."""
    return DataLoader(ValidationImageDataset(root), batch_size=batch_size, num_workers=num_workers)

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
import pandas as pd
from typing import Literal
from datetime import datetime
from time import time
import json

from gs_ml_models.load_data import load_binary_labels_csv
from gs_ml_models.binary_splat_classifiers.simple_cnn.model import SimpleCNNClassifier

PROJECT = Path.cwd()
RESULTS = PROJECT / "results"
DATA = next(
    (
        p
        for p in (PROJECT / "data", PROJECT / "src" / "gs_ml_models" / "data")
        if (p / "binary_labels.csv").exists()
    ),
    None,
)
if DATA is None:
    raise FileNotFoundError(
        "Could not find binary_labels.csv in <project>/data or <project>/src/gs_ml_models/data"
    )

IMG_DIR = DATA / "classification_data"

# Scene split. The test scenes are used only once, at the very end.
TRAIN_SETS = ["d1-1", "d2-1", "japanese-1", "574-1", "738-1", "curasao-1", "panama-1"]
VAL_SETS = ["marine-1", "642-1"]
TEST_SETS = ["d3-1", "saltpond-1"]

# Max images per scene. 150 gives ~1050 train / 300 val / 300 test images
# (about 6 GB of RAM). Use None to load every image of these scenes (needs
# roughly 25 GB of RAM).
N_PER_SET = 150

EPOCHS = 30
BATCH_SIZE = 16
SEEDS = [0, 1, 2]

# Configurations compared on the validation scenes.
CONFIGS = [
    {"lr": 1e-3},

]

LABELS = "training_suitable"
# There are 3 available methods of treating ambigous images while
# computing f1 score: treating as suitable, unsuitable or ignoring 
# ambigous images.
FILTER_AMB_MODE = "unsuitable"

def load_sets(df: pd.DataFrame, names, n_per_set: int):
    """Load up to n_per_set random images from each of the given scenes.

    The array is allocated once and filled image by image, which avoids the
    extra copies that np.stack / np.concatenate would make.

    Returns:
        X: float32 array (B, 3, 480, 640), values in [0, 1].
        y: float32 array (B,), the matching labels.
    """
    selected = []
    for name in names:
        rows = df[df["set"] == name]
        if n_per_set is not None and len(rows) > n_per_set:
            rows = rows.sample(n_per_set, random_state=0)
        selected.append(rows)
    rows = pd.concat(selected)

    X = np.empty((len(rows), 3, 480, 640), dtype=np.float32)
    for k, (set_name, img_id) in enumerate(zip(rows["set"], rows["id"])):
        with Image.open(IMG_DIR / set_name / img_id) as img:
            pixels = np.asarray(img.convert("RGB"), dtype=np.float32)
        X[k] = pixels.transpose(2, 0, 1) / 255.0  # (H, W, 3) -> (3, H, W)
        if (k + 1) % 200 == 0:
            print(f"  loaded {k + 1}/{len(rows)}")
    y = rows[LABELS].to_numpy(dtype=np.float32)
    return X, y


def evaluate_scores(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    ''' Returns MAE and MSE '''
    y_true = torch.as_tensor(y_true).detach().cpu().numpy().reshape(-1)
    y_pred = torch.as_tensor(y_pred).detach().cpu().numpy().reshape(-1)
    
    err = np.abs(y_pred - y_true)
    
    return {
        "MAE": float(err.mean()),
        "MSE": float((err ** 2).mean()),
    }

def evaluate_filtering(
    y_true: torch.Tensor, 
    y_pred_binary: torch.Tensor, 
    ambigous_mode: Literal["suitable", "unsuitable", "ignore"]
    ):
    y_true = torch.as_tensor(y_true).detach().cpu().numpy().reshape(-1).copy()
    y_pred_binary = (
        torch.as_tensor(y_pred_binary).detach().cpu().numpy().reshape(-1)
    )
    ''' Returns f1 score (classification) '''
    
    if ambigous_mode == "suitable":
        y_true[y_true == 0.5] = 1
    elif ambigous_mode == "unsuitable":
        y_true[y_true == 0.5] = 0
    elif ambigous_mode == "ignore":
        mask = y_true != 0.5
        y_true = y_true[mask]
        y_pred_binary = y_pred_binary[mask]
    else:
        raise ValueError(f"Unknown ambiguous_mode: {ambiguous_mode}")
        
    return f1_score(y_true, y_pred_binary, zero_division=0)

def baseline_metrics(y_train: torch.Tensor, y: torch.Tensor):
    """Metrics of constant predictions (training mean / median) on labels y."""
    mean_pred = np.full_like(y, y_train.mean())
    median_pred = np.full_like(y, np.median(y_train))
    return {
        "baseline_mean": evaluate_scores(y, mean_pred),
        "baseline_median": evaluate_scores(y, median_pred),
    }
    
def train_model(config, seed, X, y):
    """Train a fresh model with the given config and random seed."""
    torch.manual_seed(seed)  # fixes the weight init and the batch shuffling
    model = SimpleCNNClassifier(epochs=EPOCHS, batch_size=BATCH_SIZE, **config)
    model.fit(X, y)
    return model

def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    print(f"PyTorch {torch.__version__}, device: {gpu_name}")
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available, training will be very slow.")

    df = load_binary_labels_csv(DATA / "binary_labels.csv")
    RESULTS.mkdir(exist_ok=True)

    print("Loading data...")
    print("train scenes:")
    X_train, y_train = load_sets(df, TRAIN_SETS, N_PER_SET)
    print("validation scenes:")
    X_val, y_val = load_sets(df, VAL_SETS, N_PER_SET)
    print("test scenes:")
    X_test, y_test = load_sets(df, TEST_SETS, N_PER_SET)
    print(f"train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)} images")

    # Save the settings so the run can be reproduced and described later.
    with open(RESULTS / "run_settings.json", "w") as f:
        json.dump(
            {
                "date": datetime.now().isoformat(timespec="seconds"),
                "torch": torch.__version__,
                "device": gpu_name,
                "data": str(DATA),
                "train_sets": TRAIN_SETS,
                "val_sets": VAL_SETS,
                "test_sets": TEST_SETS,
                "n_per_set": N_PER_SET,
                "n_images": {
                    "train": len(X_train),
                    "val": len(X_val),
                    "test": len(X_test),
                },
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "seeds": SEEDS,
                "configs": CONFIGS,
            },
            f,
            indent=2,
        )

    # Step 1: compare configurations on the validation scenes

    search_rows = []
    for cfg_id, cfg in enumerate(CONFIGS):
        for seed in SEEDS:
            print(f"\n=== config {cfg_id} {cfg}, seed {seed} ===")
            start = time()
            model = train_model(cfg, seed, X_train, y_train)
            search_rows.append(
                {
                    "cfg_id": cfg_id,
                    "config": str(cfg),
                    "seed": seed,
                    "train_MAE": evaluate_scores(y_train, model.predict(X_train))["MAE"],
                    "val_MAE": evaluate_scores(y_val, model.predict(X_val))["MAE"],
                    "train_f1_score": evaluate_filtering(
                        y_train, model.classify(X_train), FILTER_AMB_MODE
                    ),
                    "val_f1_score": evaluate_filtering(
                        y_val, model.classify(X_val), FILTER_AMB_MODE
                    ),
                    "seconds": round(time() - start),
                }
            )
            # Save after every run so nothing is lost if the script is interrupted.
            pd.DataFrame(search_rows).to_csv(RESULTS / "validation_runs.csv", index=False)
            del model
            torch.cuda.empty_cache()

    search = pd.DataFrame(search_rows)

    summary = search.groupby(["cfg_id", "config"])[
        ["train_MAE", "val_MAE", "train_f1_score", "val_f1_score"]
        ].agg(["mean", "std"])
    summary.to_csv(RESULTS / "validation_summary.csv")
    print("\nValidation results (mean and std over seeds):")
    print(summary.round(3))

    val_base = baseline_metrics(y_train, y_val)
    print("\nValidation baselines (MAE):")
    print({k: round(float(v["MAE"]), 3) for k, v in val_base.items()})

    best_id = int(search.groupby("cfg_id")["val_MAE"].mean().idxmin())
    best_cfg = CONFIGS[best_id]
    print(f"\nBest configuration on validation: {best_cfg}")

    # Step 2: evaluate the best configuration once on the test scenes

    test_rows = []
    for seed in SEEDS:
        print(f"\n=== TEST run, seed {seed} ===")
        model = train_model(best_cfg, seed, X_train, y_train)
        test_rows.append(
            {
                "seed": seed,
                "train_MAE": evaluate_scores(y_train, model.predict(X_train))["MAE"],
                **evaluate_scores(y_test, model.predict(X_test)),
                "test_f1_score": evaluate_filtering(
                    y_test, model.classify(X_test), FILTER_AMB_MODE
                ),
            }
        )
        if seed == SEEDS[0]:
            model.save(RESULTS / "best_model.pt")
        del model
        torch.cuda.empty_cache()

    test = pd.DataFrame(test_rows)
    test.to_csv(RESULTS / "test_runs.csv", index=False)

    test_summary = test.drop(columns="seed").agg(["mean", "std"]).round(3).T
    test_summary.to_csv(RESULTS / "test_summary.csv")
    print(f"\nTest results of {best_cfg} (mean and std over seeds):")
    print(test_summary)

    test_base = pd.DataFrame(baseline_metrics(y_train, y_test)).round(3)
    test_base.to_csv(RESULTS / "test_baselines.csv")
    print("\nTest baselines (constant predictions from the training labels):")
    print(test_base)

    print(f"\nDone. Results saved in {RESULTS}")


if __name__ == "__main__":
    main()

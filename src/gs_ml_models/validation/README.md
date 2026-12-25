# Validation set evaluation

## Train a binary classifier

For binary quality classification, train the CNN using its fair loader:

```bash
uv run train_classifier --model simple-cnn \
  --scenes d1-1 japanese-1 panama-1 --device cuda \
  --output models/simple-cnn.pt \
  --model-kwargs '{"epochs":30,"batch_size":16}'
```

The default label column is `training_suitable` in `data/binary_labels.csv`;
use `--label-column` or `--labels` to override these. It loads images on demand and samples scenes and their available quality
labels equally in expectation. Ambiguous labels remain 0.5. Use
`--samples-per-epoch` to set the number of draws and `--num-workers` for image
loading. Sampling is with replacement; absent labels cannot be balanced within
a scene. After each epoch it reports training and validation mean squared
error, evaluating all validation images once. Validation targets are 1 for
`good` and 0 for `bad` and `very_bad`; the saved checkpoint is the epoch with
the lowest validation loss. Use `--validation-data` for a different directory.
Because this set selects the model, use a separate held-out set for an unbiased
final evaluation.
The listed scenes are an example, not a validated split. Select scenes and
verify that the validation images do not overlap the training data before
using the results to assess generalization.

## Evaluate a checkpoint

Evaluate a saved classifier on `data/validation_set/<category>/<scene>/<image>`:

```bash
uv run python -m gs_ml_models.validation.evaluate --model simple-cnn \
  --checkpoint path/to/model.pt --threshold 0.25 0.5 0.75 --output results/validation
```

The built-in model alias is `simple-cnn`; its checkpoint must be produced by
the model's `save()` method.
New models can be loaded without changing the evaluator:

```bash
uv run python -m gs_ml_models.validation.evaluate \
  --model my_package.my_model:MyClassifier \
  --checkpoint path/to/model.pt --threshold 0.7 --output results/validation \
  --load-kwargs '{"device":"cpu"}'
```

The importable class must provide `load(checkpoint, **kwargs)` and return an
object with `predict(batch)`. The batch is a float32 Torch tensor with shape
`(B, 3, 480, 640)` and values in `[0, 1]`. Predictions must be a NumPy array or
Torch tensor containing finite quality scores in `[0, 1]` with shape `(B,)`. Use a small wrapper for models with different
loading, input, or output conventions. The import path must be available in the
Python environment. Importing a model executes its Python module, so only use
model code and checkpoints you trust. `--load-kwargs` is a JSON object passed
to `load`; `--device` is a convenient alternative for the `device` keyword.
Choose thresholds before evaluating. A quality score at or above the threshold
is accepted. `good` is treated as acceptable, and `bad` and `very_bad` as
unacceptable. Their separate counts
and acceptance rates remain in the report.

The script writes `report.md` with overall accuracy, false positive and false
negative rates, and a table of category accuracies for each scene. Positive
means good: the false positive rate is the fraction of bad and very bad images
accepted, and the false negative rate is the fraction of good images rejected.
The table includes correct and total counts; missing categories are shown as
N/A. `summary.json` contains the same metrics and detailed counts (undefined
rates are `null`), and `predictions.csv` records scores and decisions per image.
With multiple thresholds, inference runs once and each threshold gets its own
`threshold_<value>/` directory containing these files. The top-level
`threshold_comparison.csv` compares overall accuracy and error rates. With one
threshold, files are written directly to the output directory. If choosing a
threshold using this set, evaluate the selected threshold on separate held-out
data for an unbiased final assessment.
Use `--resize crop|pad|stretch` to select preprocessing (default: crop),
`--device` for Torch models, and `--data` for another dataset root. Record the
chosen preprocessing and threshold when comparing models. Verify validation
images do not overlap training data before interpreting the results.

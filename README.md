# gs-ml-models

This is a repository for the machine learning models used in our project.
It servers as a unified way of dealing with our datasets and models, allowing for easy experimentation and consistent
deployment by different members of the team.

## Local setup

### Virtual environment

To setup the environment locally, it is recommended to use a virtual environment with [uv](https://docs.astral.sh/uv/).

If you have uv installed, setup the virtual environment by running:

```bash
uv venv
uv pip install -e .
```

To have access to the package in your current shell (for example in the python REPL) run the following command

```bash
source .venv/bin/activate
```

This imports all the package's scripts into the shell, allowing for convenient usage. In general though, this is not necessary if you run python scripts through `uv run <script>`.

### Data

The data loading functions assume that our data is stored in the `data` directory, with `classification_data` containing synthetic images, and `splatdata.csv` containing the labels. All the data loading functions allow for custom paths, but using the default path will help if the paths change later. The exact data storage convention is subject to change, so keep that in mind.

For binary quality labels, `load_fair_binary_batches` provides a reusable
PyTorch DataLoader that reads images on demand:

```python
from gs_ml_models.load_data import load_fair_binary_batches

loader = load_fair_binary_batches(
    scenes=["d1-1", "japanese-1"], batch_size=16, seed=42,
    # label_column="training_suitable",  # default
)
for images, labels in loader:
    pass  # images: (B, 3, 480, 640), float32 [0, 1]; labels: (B,)
```

Each draw chooses a scene uniformly, then one of the label values present in
that scene uniformly, then an image in that group uniformly. Labels 0 (bad),
0.5 (ambiguous), and 1 (good) remain distinct. If a scene lacks a label, its
available labels share its probability; global label proportions may therefore
be unequal. Sampling is with replacement and balances probabilities, not each
individual batch. `samples_per_epoch` defaults to the number of selected rows;
`num_workers`, image directory and label path are configurable. Recreating the
loader with the same seed reproduces its sampling sequence. The
`train_classifier --model simple-cnn` command uses this loader.

## Validation set evaluation

See the [validation README](src/gs_ml_models/validation/README.md) for dataset layout, model interfaces, and evaluation reports.

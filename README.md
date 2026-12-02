# How Much Fine-Tuning Is Enough?

An empirical comparison of transfer learning strategies for fine-grained image classification on the Oxford-IIIT Pet Dataset.

## Current baseline

`code/train_feature_extraction.py` trains an ImageNet-pretrained ResNet18 with its feature extractor frozen and a new 37-class head. It creates a stratified training and validation split from the dataset's `trainval` partition, keeps the official test partition separate, and supports training subsets such as 20%, 50%, and 100%.

The script downloads the dataset and pretrained weights when needed. It writes metrics, per-epoch history, a confusion matrix, plots, and a best-validation checkpoint under the selected results directory. Raw data and model checkpoints are excluded from Git; result summaries and figures can be committed.

## Setup

From the repository root, create and activate a Python environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
```

## Run the first baseline

```bash
python code/train_feature_extraction.py --train-fraction 0.2 --output-dir results/feature_extraction_20pct
```

To run the same strategy with all available training examples:

```bash
python code/train_feature_extraction.py --train-fraction 1.0 --output-dir results/feature_extraction_100pct
```

Use `--device cpu` or `--device cuda` to select a device explicitly. By default, the script uses CUDA when available and CPU otherwise.

## Baseline outputs

- `metrics.json`: test accuracy, macro F1, training time, trainable parameter count, and generalization gap.
- `history.csv`: training and validation loss and accuracy for each epoch.
- `confusion_matrix.csv`: true-class by predicted-class counts.
- `learning_curves.png` and `confusion_matrix.png`: visual summaries.
- `best_model.pt`: checkpoint selected by validation accuracy.

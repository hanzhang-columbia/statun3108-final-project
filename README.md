# How Much Fine-Tuning Is Enough?

A controlled study of ImageNet-pretrained ResNet18 transfer learning on the 37-breed Oxford-IIIT Pet dataset.

**Status:** the experimental pipeline and report draft are implemented. Real Oxford-IIIT Pet experiments have not been run in this delivery. Synthetic smoke tests verify software behavior only. The original proposal is retained unchanged.

中文使用说明见 [开始使用.txt](docs/开始使用.txt)。

[Open the notebook in Google Colab](https://colab.research.google.com/github/hanzhang-columbia/statun3108-final-project/blob/proposal/fine-tuning-transfer-learning/notebooks/run_in_colab.ipynb).

## Research design

| Strategy | Updated parameters | Backbone learning rate |
| --- | --- | --- |
| Feature extraction | Classification head | Frozen |
| Partial fine tuning | `layer4` and classification head | 0.0001 |
| Full fine tuning | All parameters | 0.0001 |

Every strategy uses a head learning rate of 0.001, AdamW, weight decay 0.0001, cosine decay, 15 epochs, and batch size 32. BatchNorm running statistics are frozen in the primary experiment; affine parameters follow the strategy's trainability. Treat this as a comparison of specified transfer-learning recipes, not a universal optimum for each method.

The main grid has 3 strategies × 3 data fractions (20%, 50%, 100%) × 3 training seeds (42, 43, 44) = **27 runs**. The data split seed remains 42. Fractions refer to the training portion **after** holding out validation. Smaller fractions are nested within larger fractions. All methods and training seeds use the same selected examples for each fraction. See [the protocol](docs/experiment_protocol.md) for statistical interpretation and limitations.

## Install

Use Python 3.9–3.12; the pinned packages require an environment with compatible wheels. From this repository's root:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
```

The exact direct dependency versions are pinned. The local checks used Python 3.9.6 on Apple Silicon, CPU. Each run records actual library versions and source fingerprints. CUDA comparisons should use the same GPU, package versions, batch size, and worker count. GPU training is recommended for the complete grid. Dataset downloads require roughly 800 MB, plus extracted files, pretrained weights, and checkpoints. Plan for several GB of disk space.

## Verify before expensive training

```bash
python -m unittest discover -s tests -v
python code/run_experiments.py --smoke-test --epochs 1 --fractions 0.2 --seeds 42 --results-dir results/smoke --device cpu --execute
python code/evaluate.py --results-dir results/smoke --device cpu
python code/summarize_results.py --results-dir results/smoke --include-synthetic
```

Smoke mode uses balanced random 64×64 tensors and random model weights; it downloads nothing. Its outputs are marked synthetic and are rejected by the research summarizer unless `--include-synthetic` is explicitly supplied. Never put smoke scores in the final report.

## Train the main experiment

First print the planned commands without starting training:

```bash
python code/run_experiments.py --results-dir results/main --device cuda
```

Then execute the fixed protocol:

```bash
python code/run_experiments.py --results-dir results/main --device cuda --execute
```

Use `--device mps` for Apple Silicon, `--device cpu` for CPU, or `--device auto`. The first real run downloads images and ImageNet weights. `--no-download` disables dataset downloads only; pretrained weights still need to be cached. Do not change settings or source code partway through a suite. Repeating the identical command skips completed runs after checking their configuration. Incomplete runs are never treated as complete; move an interrupted run's folder aside before rerunning. This is restart at the run level, not resumption of an optimizer state.

For an individual run:

```bash
python code/train.py --strategy partial_fine_tuning --train-fraction 0.2 --seed 42 --output-dir results/partial_example --device cuda
```

`code/train_feature_extraction.py` remains available for the original baseline command. Output directories must be empty to avoid silently overwriting results. Compared with the original baseline, the unified primary recipe uses AdamW, cosine decay, and 15 epochs; rerun the frozen baseline for valid comparisons rather than mixing older results with this suite.

## Fix choices on validation, then evaluate test

```bash
python code/summarize_results.py --results-dir results/main
```

Inspect validation scores, convergence, and training time. If a learning-rate pilot or protocol change is needed, use a separate results directory and only validation data. Freeze the final protocol before opening any test results. Record that decision in the report. Then evaluate every prespecified checkpoint once:

```bash
python code/evaluate.py --results-dir results/main --device cuda
python code/summarize_results.py --results-dir results/main
```

The evaluator skips runs that already have test results. Move dataset locations with `--data-dir /new/path` if needed. Checkpoints contain model weights and class order; they do not require an ImageNet weight download during evaluation.

The suite does not touch test data during training. The official torchvision trainval/test partition is respected. This isolates test selection from model development, but does not guarantee the original dataset has no duplicate images or overlap with ImageNet pretraining.

## Outputs

Each run contains:

- `config.json`, `environment.json`, `split.json`: configuration, software/hardware, source hash, split indices and image IDs.
- `history.csv`, `learning_curves.png`: augmented training metrics and deterministic validation metrics per epoch.
- `best_model.pt`: checkpoint selected by validation accuracy, then validation loss, then earliest epoch.
- `metrics.json`: completion marker, validation performance, deterministic training accuracy, parameters and timing.
- After test evaluation: `predictions.csv`, `per_class_metrics.csv`, `confusion_matrix.csv`, `confusion_matrix.png`, and added test metrics.

`summary/` contains per-run values, grouped means and sample standard deviations, paired differences with exploratory t intervals, a comparison figure, and `results_table.tex`. Each metric has its own sample count; inspect these counts before reporting an incomplete suite. With one seed, SD and intervals are left blank, not represented as zero.

Training time measures synchronized training batches including input loading. Loop time additionally includes validation and best-state copying. Neither includes dataset/weight downloads, model setup, final train/test evaluation, or plotting. Timing includes first-epoch startup and is not a calibrated throughput benchmark.

## Report and Colab

- [English report draft](report/final_report.tex): introduction, hypotheses, methods, analysis plan, limitations, and explicit fields for results and conclusions.
- [Experiment protocol](docs/experiment_protocol.md): operational definitions and reporting requirements.
- [Google Colab notebook](notebooks/run_in_colab.ipynb): clone this GitHub branch, install, test, run the main grid, evaluate and download outputs. The setup cell prints the checked-out commit and reuses it on reruns. Select a GPU runtime first. Set the execution switches deliberately.
- [Validation record](docs/validation_record.txt): what was actually checked in this delivery.

Compile the report from the `report` directory in a LaTeX environment:

```bash
pdflatex final_report.tex
pdflatex final_report.tex
```

After the main suite is summarized, the report automatically includes `../results/main/summary/results_table.tex` and `comparison.png`. Replace all pending statements using actual output before submission. Add authors, course-specific requirements, hardware, and measured results; no conclusions about winning strategies are supplied without evidence.

## Sources

- Parkhi et al. (2012), [Cats and Dogs and the Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [Torchvision ResNet18 weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).

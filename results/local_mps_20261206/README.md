# Local MPS experiment results — 2026-12-06

Completed on an Apple M4 Pro (24 GiB RAM) using the MPS GPU backend. This is a separate local study; its scores and timings are not pooled with the Colab validation archive.

## Experiment

- Oxford-IIIT Pet classification with ImageNet-pretrained ResNet18 (37 classes).
- 27 real-data runs: 3 strategies × 3 training fractions × 3 training seeds (42, 43, 44).
- 15 epochs per run, batch size 32, one CPU thread, zero data-loader workers.
- Fixed stratified validation split (seed 42): 551 validation images and 3,129 available training images.
- Per-class subsampling gives 625, 1,549, and 3,129 training images at the nominal 20%, 50%, and 100% budgets.
- All 27 validation-selected checkpoints were evaluated on the official held-out test set (3,669 images).
- Source commit: `ce50e8d22c9c2c471a70584657256c39b3ed438a`; source hashes and protocol are in `study_plan.json`.

## Test accuracy

Mean ± sample standard deviation across three training seeds, in percent.

| Strategy | 20% | 50% | 100% |
|---|---:|---:|---:|
| Feature extraction | 87.26 ± 0.53 | 89.10 ± 0.40 | 89.76 ± 0.11 |
| Partial fine-tuning | 85.02 ± 0.51 | 88.53 ± 0.68 | 89.83 ± 0.74 |
| Full fine-tuning | 83.57 ± 0.67 | 87.99 ± 0.37 | 89.88 ± 0.55 |

![Validation/test accuracy, macro F1, and training time](comparison.png)

## Interpretation

Feature extraction had the highest mean test accuracy at the two smaller training budgets. At the full budget, all three strategies reached approximately 89.8% accuracy. Full fine-tuning improved mean accuracy over feature extraction by about 0.12 percentage points while taking about twice as long to train (243 versus 120 seconds per run, excluding download, test evaluation, and other workflow overhead).

The strategy-selection rule was frozen before inspecting test results: select the fastest strategy among those within one percentage point of the highest mean validation accuracy. It selected feature extraction at all three budgets. The reported test maximum does not override that decision. See `validation_decision.json` and the pre-test `validation_summary.csv`.

There are only three training seeds on one fixed data split. Standard deviations and exploratory, unadjusted paired intervals describe seed variation conditional on that split; they do not establish general statistical superiority.

## Files

- `summary.csv`, `runs.csv`: grouped statistics and all 27 run-level scores.
- `paired_differences.csv`: exploratory paired seed comparisons.
- `results_table.tex`: table suitable for the English report.
- `study_plan.json`, `dataset_provenance.json`: source, hardware, protocol, and dataset provenance.
- `verification.json`: independent checks of 99,063 test predictions, metrics, confusion matrices, checkpoint selection, and disjoint train/validation/test IDs.
- `local_results_small.zip`: complete small-artifact archive (298 files), including frozen code, per-run configurations, split metadata, histories, learning curves, metrics, predictions, confusion matrices, validation-only summaries, final summaries, and the run log.

The ZIP preserves its `local_experiment_20261206/` directory. Dataset images and all 27 `.pt` checkpoint files are excluded from this upload; the checkpoints remain on the local experiment machine. The archived commands/configurations retain original local paths, which must be adapted when reproducing elsewhere.

Archive SHA-256: `f7583d0f422e707d98ae70893b15385d313b7226f8f1f9cedd5ac2aa3180cfeb`.

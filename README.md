# How Much Fine-Tuning Is Enough?

A controlled transfer-learning study comparing feature extraction, partial fine-tuning, and full fine-tuning of ImageNet-pretrained ResNet18 on the 37-class Oxford-IIIT Pet dataset.

<sub>Completed study · 27 real-data runs · Apple M4 Pro (MPS) · December 6, 2026</sub>

## Project summary

This project investigates how much of a pretrained image classifier needs to be updated when the target task has different amounts of labeled data. We compare three ResNet18 transfer-learning strategies at 20%, 50%, and 100% of the available training data, using three paired training seeds per condition.

**All 27 real-data training runs and their held-out test evaluations are complete.** The archived verification record confirms 27 completed runs, 27 validation-selected checkpoints, 99,063 independently checked test predictions, and three seeds in each of the nine experimental groups.

The main result is that **feature extraction offered the best accuracy–compute trade-off in this experiment**. It achieved the highest mean test accuracy at the 20% and 50% data budgets. At 100% data, all three strategies were close to 89.8% test accuracy, while full fine-tuning took about twice as long as feature extraction.

## Research questions

1. At a fixed training-data fraction, how do feature extraction, partial fine-tuning, and full fine-tuning compare in test accuracy and macro F1?
2. What additional training time and trainable parameters accompany deeper adaptation?
3. Does the benefit of deeper adaptation change as more labeled training data become available?

## Experimental design

### Dataset and split

- **Dataset:** Oxford-IIIT Pet, 37 breeds, using the official torchvision trainval/test partitions.
- **Validation:** 551 images, held out stratified from trainval with split seed 42.
- **Training pool:** 3,129 images after the validation holdout.
- **Training budgets:** 625 images (nominal 20%), 1,549 images (nominal 50%), and 3,129 images (100%). Per-class rounding means the realized fractions are approximate.
- **Test:** 3,669 official held-out images. Test data were not used for training, checkpoint selection, or strategy selection.

### Compared strategies

| Strategy | Trainable components | Trainable parameters |
|---|---|---:|
| Feature extraction | Classification head (fc) | 18,981 |
| Partial fine-tuning | Final residual stage (layer4) and fc | 8,412,709 |
| Full fine-tuning | Entire ResNet18 | 11,195,493 |

### Shared training protocol

| Setting | Value |
|---|---|
| Pretrained backbone | ResNet18, ImageNet-1K V1 |
| Optimizer | AdamW |
| Head learning rate | 0.001 |
| Active backbone learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Learning-rate schedule | Cosine decay |
| Epochs | 15 |
| Batch size | 32 |
| BatchNorm running statistics | Frozen |
| Training seeds | 42, 43, 44 |
| Hardware | Apple M4 Pro, 24 GiB RAM, MPS |
| CPU threads / data-loader workers | 1 / 0 |

The complete grid is 3 strategies × 3 training fractions × 3 seeds = **27 runs**. Training subsets are stratified and nested across fractions. The same data split and subset selection are used across strategies and seeds.

## Results

All values below are mean ± sample standard deviation across three training seeds. Accuracy and macro F1 are percentages.

### Held-out test performance

| Strategy | Training data | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Feature extraction | 20% | **87.26 ± 0.53** | **87.08 ± 0.54** |
| Feature extraction | 50% | **89.10 ± 0.40** | **88.94 ± 0.41** |
| Feature extraction | 100% | 89.76 ± 0.11 | 89.63 ± 0.13 |
| Partial fine-tuning | 20% | 85.02 ± 0.51 | 85.01 ± 0.52 |
| Partial fine-tuning | 50% | 88.53 ± 0.68 | 88.43 ± 0.71 |
| Partial fine-tuning | 100% | 89.83 ± 0.74 | 89.71 ± 0.73 |
| Full fine-tuning | 20% | 83.57 ± 0.67 | 83.54 ± 0.76 |
| Full fine-tuning | 50% | 87.99 ± 0.37 | 87.95 ± 0.38 |
| Full fine-tuning | 100% | **89.88 ± 0.55** | **89.81 ± 0.52** |

### Mean training time per run

Training time is the synchronized training-loop time including data loading. It excludes downloads, setup, final test evaluation, and plotting.

| Strategy | 20% data | 50% data | 100% data |
|---|---:|---:|---:|
| Feature extraction | 24.0 s | 59.9 s | 120.2 s |
| Partial fine-tuning | 29.3 s | 72.6 s | 146.5 s |
| Full fine-tuning | 48.9 s | 121.3 s | 243.0 s |

### Result visualization

![Validation and test accuracy, macro F1, and training time across strategies and data fractions](results/local_mps_20261206/comparison.png)

The full numerical table is also available in [LaTeX format](results/local_mps_20261206/results_table.tex).

## Key findings

- **At 20% and 50% training data, feature extraction performed best.** Its mean test accuracy was 87.26% and 89.10%, respectively, above the partial and full fine-tuning results.
- **At 100% training data, the three strategies converged to similar test accuracy.** Feature extraction reached 89.76%, partial fine-tuning 89.83%, and full fine-tuning 89.88%.
- **The small full-data accuracy difference came with a substantial time cost.** Full fine-tuning took about 243 seconds per run, compared with about 120 seconds for feature extraction. Its mean test accuracy advantage over feature extraction was only about 0.12 percentage points.
- **The pre-specified validation decision rule selected feature extraction at all three data budgets.** The rule was frozen before test evaluation: among strategies within one percentage point of the highest mean validation accuracy, choose the one with lower mean training time. Test scores were not used to make this selection.

These findings apply to the tested ResNet18 recipes, dataset, fixed split, and 15-epoch budget. They do not establish that feature extraction is universally better than fine-tuning.

## Statistical interpretation and limitations

Each cell has three training seeds on one fixed data split. The reported standard deviations and exploratory paired intervals describe variation across those seeds conditional on that split; they do not measure variation across new dataset splits. The paired intervals are unadjusted for multiple comparisons and should not be treated as confirmatory significance tests.

The experiment studies one dataset and one backbone. ImageNet pretraining may include related animal categories, and original image-level overlap with pretraining data was not audited. The fixed learning-rate schedule and epoch budget may also favor some recipes over others. Training time is specific to the recorded Apple M4 Pro/MPS environment and should not be compared directly with timings from other hardware.

## Reproducibility and artifacts

The completed local study is archived under [results/local_mps_20261206/](results/local_mps_20261206/).

- [Experiment details and result notes](results/local_mps_20261206/README.md)
- [Grouped summary CSV](results/local_mps_20261206/summary.csv)
- [All 27 run-level results](results/local_mps_20261206/runs.csv)
- [Paired seed differences and exploratory intervals](results/local_mps_20261206/paired_differences.csv)
- [Validation-only strategy selection](results/local_mps_20261206/validation_decision.json)
- [Independent verification record](results/local_mps_20261206/verification.json)
- [Dataset provenance](results/local_mps_20261206/dataset_provenance.json)
- [Study configuration and hardware details](results/local_mps_20261206/study_plan.json)
- [Downloadable archive of 298 small artifacts](results/local_mps_20261206/local_results_small.zip)

The archive includes frozen source code, run configurations, split metadata, training histories, learning curves, metrics, predictions, confusion matrices, summaries, and logs. Dataset images and the 27 PyTorch checkpoint files are intentionally excluded; the checkpoints remain on the original experiment machine. Some archived commands contain original local paths and need adjustment before reuse elsewhere.

To install the project dependencies and run the software tests:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
python -m unittest discover -s tests -v
```

The experiment protocol and analysis implementation are documented in [docs/experiment_protocol.md](docs/experiment_protocol.md). A Google Colab notebook for running the experiment pipeline is available [here](https://colab.research.google.com/github/hanzhang-columbia/statun3108-final-project/blob/proposal/fine-tuning-transfer-learning/notebooks/run_in_colab.ipynb).

## References

- Parkhi et al. (2012), [Cats and Dogs / Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [Torchvision ResNet18 weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).

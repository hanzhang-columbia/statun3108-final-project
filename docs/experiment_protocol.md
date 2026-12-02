# Experiment protocol

## Questions and hypotheses

RQ1: At a fixed training-data fraction, how do frozen, partial, and full transfer-learning recipes differ in test accuracy and macro F1?

RQ2: What additional training time and trainable-parameter count accompany each recipe's performance?

RQ3: Does the observed advantage of deeper adaptation change between 20%, 50%, and 100% data?

The directional hypothesis is that deeper adaptation may improve accuracy when sufficient data are available, while its additional variance and optimization demands may offset that benefit at low data fractions. This is a hypothesis, not a finding. A validation learning-rate pilot is allowed before fixing the final grid. The grid alone does not prove that any method was optimally tuned.

## Dataset and splits

Use torchvision's official OxfordIIITPet `trainval` and `test` partitions and the category target. Do not re-split the official test partition. Within `trainval`, hold out 15% of each class using split seed 42 and per-class rounding, leaving at least one training and one validation image. Choose 20%, 50%, or 100% of each remaining training class using split seed 43 and deterministic shuffled prefixes. Per-class rounding makes actual counts approximate percentages; use recorded counts in the report.

The split seed and subset seed do not change across training seeds. Save all selected indices, image IDs, and their fingerprints. Pair strategy comparisons within training seed. These three repetitions estimate variation from model initialization, data ordering, and augmentation on one data partition. They do not estimate uncertainty from collecting a new dataset or choosing a new split.

## Model and optimization

Use the explicit `ResNet18_Weights.IMAGENET1K_V1` checkpoint with a new 37-output linear layer. Reset the random seed before model construction; a given training seed gets the same starting backbone and head in each recipe. All recipes use identical augmentation, batch size, optimizer family, weight decay, number of epochs, and learning-rate schedule. Head LR is 0.001; active backbone LR is 0.0001. AdamW has weight decay 0.0001, and cosine scheduling decays each group over 15 epochs. There is no early stopping. Choose the best validation accuracy; break ties by lower validation loss and then earlier epoch.

Feature extraction updates only `fc`. Partial fine tuning updates `layer4` and `fc` (the last residual stage, containing two basic blocks). Full fine tuning updates all parameters. The primary protocol freezes BatchNorm running mean/variance in all recipes. Its affine weights are trainable only where the recipe permits. This makes BatchNorm behavior explicit rather than accidentally adapting a supposedly frozen backbone. An optional `--batchnorm trainable` experiment updates running statistics only inside active modules and must use a separate suite.

Training images receive RandomResizedCrop at 224 pixels with scale 0.7–1.0, random horizontal flip, tensor conversion, and ImageNet normalization. Deterministic evaluation uses the selected weights' preprocessing: resize, center crop, and normalization. All reported train/validation/test accuracies after checkpoint selection use deterministic evaluation. Per-epoch training accuracy is measured on augmented batches and is not the value used for the final generalization gap.

## Metrics and estimands

Accuracy is the proportion of correctly classified images. Macro F1 is the unweighted mean over all 37 breed F1 scores, assigning zero to an undefined class F1. Save per-class support, precision, recall, and F1, and use a row-normalized confusion matrix to compare class recalls.

The train–test generalization gap is deterministic selected-training accuracy minus test accuracy at the best validation checkpoint. Before test evaluation, report the train–validation gap separately. A smaller gap alone is not evidence of a better model; an underfit model can have a small gap and low accuracy.

Training seconds sum synchronized epochs' training loops, including data loading. Validation seconds are recorded separately. Loop seconds include validation and copying improved model states to CPU. Setup, downloads, final evaluations, and plotting are excluded. Report device and software versions; do not compare timing across different accelerators as an effect of fine-tuning depth. Trainable parameters describe optimization size, not a direct measure of FLOPs, energy, or peak memory.

## Analysis

Report every cell of the 3 × 3 grid, not only the best seed. For each cell, give mean ± sample SD across training seeds and the actual sample count. Plot accuracy and macro F1 versus training fraction. Compare training time and parameter count alongside quality. Curves show whether a fixed 15-epoch budget allowed each recipe to stabilize.

For each fraction and strategy pair, align seeds and compute differences before averaging. The summarizer reports mean difference and a two-sided 95% Student t interval with n−1 degrees of freedom. This interval concerns training-seed variation conditional on the fixed split and shared test set. It is exploratory and unadjusted for multiple comparisons. Three pairs give very weak information about distributional assumptions; avoid claims of statistical significance or population equivalence. Prefer at least five seeds if resources allow, decided before final test access.

To answer “enough” operationally, prespecify a practical validation tolerance of one percentage point: within each fraction, identify recipes whose mean validation accuracy is within 0.01 of the highest mean. Prefer the one with lower mean training time. Report all test cells descriptively after fixing this rule. This is a practical selection rule, not a noninferiority test; if uncertainty exceeds the tolerance, call the ranking unresolved.

For RQ3, compare paired advantages (e.g. full minus frozen) across fractions. Describe whether the pattern supports the proposed interaction; a higher point estimate at one fraction is not by itself evidence of an interaction. Report which breed confusions persist and inspect real example images before offering visual explanations. The code provides prediction IDs for locating those examples.

## Limits and submission requirements

One dataset, one backbone, a fixed split, and a small seed count limit generality. Pretraining may already contain related breeds; original image-level overlap is not audited. The experiments compare fixed recipes and may favor a recipe's learning-rate schedule or training budget. Frozen BatchNorm is an explicit methodological choice. Crop augmentation may omit useful body/head regions. These caveats should inform interpretation rather than be hidden.

Before submission, confirm all 27 runs and test evaluations completed, all grouping counts are three, and no synthetic output is included. Replace report placeholders with measured values; add authors, hardware, course rubric, and any changes from this protocol. Include representative learning curves, the comparison figure, per-class errors, uncertainty, cost, and a conclusion proportional to the evidence. Retain the original proposal for provenance.

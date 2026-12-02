"""Reproducible splits and metrics, independent of the deep learning runtime."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "statun3108-matplotlib"))

STRATEGIES = ("feature_extraction", "partial_fine_tuning", "full_fine_tuning")


def stratified_train_validation_split(labels, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[int(label)].append(i)
    rng = random.Random(seed)
    train, validation = [], []
    for label in sorted(groups):
        indices = groups[label][:]
        if len(indices) < 2:
            raise ValueError(f"Class {label} needs at least two examples")
        rng.shuffle(indices)
        count = min(len(indices) - 1, max(1, round(len(indices) * validation_fraction)))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def stratified_fraction(candidate_indices, labels, fraction, seed):
    """Fractions are nested for a fixed candidate list and seed, up to rounding."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    groups = defaultdict(list)
    for i in candidate_indices:
        groups[int(labels[i])].append(i)
    rng = random.Random(seed)
    selected = []
    for label in sorted(groups):
        indices = groups[label][:]
        rng.shuffle(indices)
        selected.extend(indices[:max(1, round(len(indices) * fraction))])
    rng.shuffle(selected)
    return selected


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def macro_f1(confusion):
    n = len(confusion)
    if not n or any(len(row) != n for row in confusion):
        raise ValueError("A nonempty square confusion matrix is required")
    scores = []
    for i in range(n):
        denominator = sum(confusion[i]) + sum(row[i] for row in confusion)
        scores.append(2 * confusion[i][i] / denominator if denominator else 0.0)
    return sum(scores) / n


def write_json(path, value):
    """Atomic replacement prevents interrupted writes appearing complete."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

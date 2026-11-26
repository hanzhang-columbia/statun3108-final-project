"""Train the frozen-feature ResNet18 baseline on Oxford-IIIT Pet."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights


NUM_CLASSES = 37


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a frozen-feature ResNet18 on Oxford-IIIT Pet."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/oxford-iiit-pet"),
        help="Dataset download and storage directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/feature_extraction_20pct"),
        help="Directory for metrics, plots, and model checkpoint.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.2,
        help="Fraction of the training split to use (for example, 0.2, 0.5, or 1.0).",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail if the dataset is not already present locally.",
    )
    args = parser.parse_args()

    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be greater than 0 and at most 1")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_train_validation_split(
    labels: list[int], validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split dataset indices by class so each breed is represented in both sets."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in sorted(by_class):
        class_indices = by_class[label]
        rng.shuffle(class_indices)
        if len(class_indices) < 2:
            train_indices.extend(class_indices)
            continue

        validation_count = max(1, round(len(class_indices) * validation_fraction))
        validation_count = min(validation_count, len(class_indices) - 1)
        validation_indices.extend(class_indices[:validation_count])
        train_indices.extend(class_indices[validation_count:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices


def stratified_fraction(
    candidate_indices: list[int],
    labels: list[int],
    fraction: float,
    seed: int,
) -> list[int]:
    """Select a class-balanced fraction of the available training indices."""
    if fraction == 1:
        return list(candidate_indices)

    by_class: dict[int, list[int]] = defaultdict(list)
    for index in candidate_indices:
        by_class[labels[index]].append(index)

    rng = random.Random(seed)
    selected: list[int] = []
    for label in sorted(by_class):
        class_indices = by_class[label]
        rng.shuffle(class_indices)
        count = max(1, round(len(class_indices) * fraction))
        selected.extend(class_indices[:count])

    rng.shuffle(selected)
    return selected


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but it is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_transforms(weights: ResNet18_Weights):
    normalization = weights.transforms()
    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalization.mean, std=normalization.std),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalization.mean, std=normalization.std),
        ]
    )
    return train_transform, evaluation_transform


def make_model(device: torch.device) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(device)
    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    # Keep the frozen backbone, including BatchNorm running statistics, fixed.
    model.eval()
    model.fc.train()
    loss_sum = 0.0
    correct = 0
    count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += batch_size

    return loss_sum / count, correct / count


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[list[int]]]:
    model.eval()
    confusion = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    loss_sum = 0.0
    count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = loss_function(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        count += batch_size
        for true_label, predicted_label in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
            confusion[true_label][predicted_label] += 1

    correct = sum(confusion[index][index] for index in range(NUM_CLASSES))
    return loss_sum / count, correct / count, confusion


def macro_f1(confusion: list[list[int]]) -> float:
    scores = []
    for class_id in range(NUM_CLASSES):
        true_positive = confusion[class_id][class_id]
        false_positive = sum(confusion[row][class_id] for row in range(NUM_CLASSES)) - true_positive
        false_negative = sum(confusion[class_id]) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return sum(scores) / NUM_CLASSES


def save_history(path: Path, rows: list[dict[str, float | int]]) -> None:
    fieldnames = ["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(path: Path, confusion: list[list[int]]) -> None:
    labels = [f"class_{index:02d}" for index in range(NUM_CLASSES)]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_class\\predicted_class", *labels])
        for index, row in enumerate(confusion):
            writer.writerow([labels[index], *row])


def plot_results(
    output_dir: Path,
    history: list[dict[str, float | int]],
    confusion: list[list[int]],
) -> None:
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [float(row["train_loss"]) for row in history], label="Train")
    axes[0].plot(epochs, [float(row["validation_loss"]) for row in history], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, [float(row["train_accuracy"]) for row in history], label="Train")
    axes[1].plot(epochs, [float(row["validation_accuracy"]) for row in history], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set(title="Test Confusion Matrix", xlabel="Predicted class", ylabel="True class")
    axis.set_xticks(range(NUM_CLASSES))
    axis.set_yticks(range(NUM_CLASSES))
    axis.tick_params(axis="x", labelsize=6, rotation=90)
    axis.tick_params(axis="y", labelsize=6)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    weights = ResNet18_Weights.DEFAULT
    train_transform, evaluation_transform = build_transforms(weights)
    download = not args.no_download
    trainval_for_training = datasets.OxfordIIITPet(
        root=str(args.data_dir),
        split="trainval",
        target_types="category",
        transform=train_transform,
        download=download,
    )
    trainval_for_evaluation = datasets.OxfordIIITPet(
        root=str(args.data_dir),
        split="trainval",
        target_types="category",
        transform=evaluation_transform,
        download=False,
    )
    test_dataset = datasets.OxfordIIITPet(
        root=str(args.data_dir),
        split="test",
        target_types="category",
        transform=evaluation_transform,
        download=download,
    )

    # torchvision exposes the category targets used by __getitem__ as _labels.
    labels = [int(label) for label in trainval_for_training._labels]
    train_indices, validation_indices = stratified_train_validation_split(
        labels, args.validation_fraction, args.seed
    )
    selected_train_indices = stratified_fraction(
        train_indices, labels, args.train_fraction, args.seed + 1
    )

    train_loader = DataLoader(
        Subset(trainval_for_training, selected_train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_evaluation_loader = DataLoader(
        Subset(trainval_for_evaluation, selected_train_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        Subset(trainval_for_evaluation, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = make_model(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()

    history: list[dict[str, float | int]] = []
    best_validation_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    training_seconds = 0.0

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, loss_function, device
        )
        training_seconds += time.perf_counter() - start
        validation_loss, validation_accuracy, _ = evaluate(
            model, validation_loader, loss_function, device
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train loss={train_loss:.4f}, train accuracy={train_accuracy:.3f}, "
            f"validation loss={validation_loss:.4f}, "
            f"validation accuracy={validation_accuracy:.3f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.output_dir / "best_model.pt")

    _, train_accuracy, _ = evaluate(model, train_evaluation_loader, loss_function, device)
    _, test_accuracy, test_confusion = evaluate(model, test_loader, loss_function, device)
    test_macro_f1 = macro_f1(test_confusion)

    metrics = {
        "strategy": "feature_extraction",
        "backbone": "ResNet18 ImageNet pretrained",
        "train_fraction": args.train_fraction,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "training_examples": len(selected_train_indices),
        "validation_examples": len(validation_indices),
        "test_examples": len(test_dataset),
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "train_accuracy": train_accuracy,
        "generalization_gap": train_accuracy - test_accuracy,
        "training_time_seconds": training_seconds,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
    }

    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    save_history(args.output_dir / "history.csv", history)
    save_confusion_matrix(args.output_dir / "confusion_matrix.csv", test_confusion)
    plot_results(args.output_dir, history, test_confusion)

    print(json.dumps(metrics, indent=2))
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

"""Controlled ResNet18 transfer-learning experiments on Oxford-IIIT Pet."""
from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import subprocess
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

from experiment_utils import (STRATEGIES, fingerprint, macro_f1, read_json,
                              stratified_fraction, stratified_train_validation_split,
                              write_json)

NUM_CLASSES = 37


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strategy", choices=STRATEGIES, default=STRATEGIES[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("results/single_run"))
    p.add_argument("--train-fraction", type=float, default=0.2)
    p.add_argument("--validation-fraction", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-lr", "--learning-rate", dest="head_lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batchnorm", choices=("frozen", "trainable"), default="frozen")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=4, help="CPU intra-op threads")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Synthetic 64px data, random weights; NOT research results")
    p.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test after training; use only after fixing the protocol")
    a = p.parse_args(argv)
    if not 0 < a.train_fraction <= 1 or not 0 < a.validation_fraction < 1:
        p.error("Invalid training or validation fraction")
    if min(a.epochs, a.batch_size, a.num_threads) < 1 or a.num_workers < 0:
        p.error("epochs, batch-size, threads must be positive; workers cannot be negative")
    if a.batch_size < 2 and a.batchnorm == "trainable":
        p.error("trainable BatchNorm needs batch-size >= 2")
    if not all(np.isfinite(x) for x in (a.head_lr, a.backbone_lr, a.weight_decay)):
        p.error("Learning rates and weight decay must be finite")
    if min(a.head_lr, a.backbone_lr) <= 0 or a.weight_decay < 0:
        p.error("Learning rates must be positive and weight decay nonnegative")
    return a


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Some MPS kernels lack deterministic implementations; record the device.
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def choose_device(requested):
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        requested = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[requested]:
        raise RuntimeError(f"Requested device {requested} is unavailable")
    return torch.device(requested)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def build_transforms():
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    norm = weights.transforms()
    train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize(norm.mean, norm.std),
    ])
    return train, weights.transforms()


class SyntheticPets(Dataset):
    """Balanced random tensors solely for an offline integration check."""
    classes = [f"synthetic_{i:02d}" for i in range(NUM_CLASSES)]

    def __init__(self, per_class=4, offset=0):
        self._labels = [i % NUM_CLASSES for i in range(NUM_CLASSES * per_class)]
        generator = torch.Generator().manual_seed(1200 + offset)
        self.images = torch.randn(len(self._labels), 3, 64, 64, generator=generator)
        self._images = [Path(f"synthetic_{offset}_{i}.jpg") for i in range(len(self._labels))]

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, i):
        return self.images[i], self._labels[i]


def load_trainval(args):
    if args.smoke_test:
        data = SyntheticPets()
        return data, data
    train_transform, eval_transform = build_transforms()
    kwargs = dict(root=str(args.data_dir), split="trainval", target_types="category")
    train = datasets.OxfordIIITPet(**kwargs, transform=train_transform, download=not args.no_download)
    evaluation = datasets.OxfordIIITPet(**kwargs, transform=eval_transform, download=False)
    return train, evaluation


def load_test(config):
    if config["smoke_test"]:
        return SyntheticPets(per_class=1, offset=1)
    _, transform = build_transforms()
    return datasets.OxfordIIITPet(root=config["data_dir"], split="test", target_types="category",
                                 transform=transform, download=False)


def make_loader(dataset, args, device, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=device.type == "cuda",
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(args.seed))


def make_model(strategy, device, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = (name.startswith("fc.") or strategy == "full_fine_tuning"
                                   or (strategy == "partial_fine_tuning" and name.startswith("layer4.")))
    return model.to(device)


def set_training_mode(model, strategy, batchnorm):
    # Frozen modules must retain pretrained BN statistics even when gradients are disabled.
    model.eval()
    model.fc.train()
    if strategy == "partial_fine_tuning":
        model.layer4.train()
    elif strategy == "full_fine_tuning":
        model.train()
    if batchnorm == "frozen":
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def make_optimizer(model, args):
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    groups = [{"params": list(model.fc.parameters()), "lr": args.head_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": args.backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def train_one_epoch(model, loader, optimizer, device, strategy, batchnorm):
    set_training_mode(model, strategy, batchnorm)
    total_loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss; inspect learning rates and data")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, correct / count


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    loss_sum, count, rows = 0.0, 0, []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        confidence, predicted = logits.softmax(1).max(1)
        truth = labels.cpu().tolist()
        guesses = predicted.cpu().tolist()
        for y, p, score in zip(truth, guesses, confidence.cpu().tolist()):
            confusion[y, p] += 1
            rows.append({"true_label": y, "predicted_label": p, "confidence": score})
        count += labels.size(0)
    return {"loss": loss_sum / count, "accuracy": float(np.trace(confusion) / count),
            "macro_f1": macro_f1(confusion.tolist())}, confusion, rows


def write_csv(path, rows, fieldnames=None):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(path, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "validation"):
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{metric}"] for r in history], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        if metric == "accuracy":
            ax.set_ylim(0, 1)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_test_outputs(output_dir, confusion, predictions, dataset, classes, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for row, image in zip(predictions, dataset._images):
        row["sample_id"] = image.stem
        row["true_class"] = classes[row["true_label"]]
        row["predicted_class"] = classes[row["predicted_label"]]
    write_csv(output_dir / "predictions.csv", predictions)
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_class/predicted_class", *classes])
        writer.writerows([[name, *row] for name, row in zip(classes, confusion.tolist())])
    per_class = []
    for i, name in enumerate(classes):
        tp, support, predicted = int(confusion[i, i]), int(confusion[i].sum()), int(confusion[:, i].sum())
        per_class.append({"class": name, "support": support,
                          "precision": tp / predicted if predicted else 0,
                          "recall": tp / support if support else 0,
                          "f1": 2 * tp / (support + predicted) if support + predicted else 0})
    write_csv(output_dir / "per_class_metrics.csv", per_class)
    fig, ax = plt.subplots(figsize=(12, 10))
    normalized = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES),
           xticklabels=classes, yticklabels=classes, xlabel="Predicted breed", ylabel="True breed",
           title="SYNTHETIC SMOKE TEST" if synthetic else "Test confusion matrix (row normalized)")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def environment(device):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                           stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=Path(__file__).parent, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "git_revision": revision, "git_dirty": dirty,
            "deterministic_algorithms": "warn_only", "cpu_threads": torch.get_num_threads(),
            "code_sha256": fingerprint({p.name: p.read_text() for p in Path(__file__).parent.glob("*.py")})}


def evaluate_run(output_dir, requested_device="auto", data_dir=None):
    """Evaluate a completed checkpoint once; keep protocol and sample identities."""
    output_dir = Path(output_dir)
    metrics = read_json(output_dir / "metrics.json")
    config = read_json(output_dir / "config.json")
    if "test_accuracy" in metrics:
        print(f"Already evaluated: {output_dir}")
        return metrics
    if metrics["config_id"] != fingerprint(config):
        raise ValueError(f"Configuration mismatch: {output_dir}")
    if data_dir is not None:
        config["data_dir"] = str(Path(data_dir).resolve())
    args = argparse.Namespace(**config)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    device = choose_device(requested_device)
    checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    if checkpoint["config_id"] != metrics["config_id"]:
        raise ValueError("Checkpoint belongs to a different configuration")
    model = make_model(args.strategy, device, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    test = load_test(config)
    if list(test.classes) != checkpoint["classes"]:
        raise ValueError("Test class order does not match training")
    loader = make_loader(test, args, device)
    synchronize(device)
    started = time.perf_counter()
    result, confusion, predictions = evaluate(model, loader, device)
    synchronize(device)
    metrics.update({f"test_{key}": value for key, value in result.items()})
    metrics.update({"test_examples": len(test),
                    "test_evaluation_seconds": time.perf_counter() - started,
                    "generalization_gap": metrics["train_accuracy"] - result["accuracy"],
                    "test_dataset_id": fingerprint([(p.stem, int(y)) for p, y in zip(test._images, test._labels)]),
                    "test_device": str(device)})
    save_test_outputs(output_dir, confusion, predictions, test, checkpoint["classes"], args.smoke_test)
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    device = choose_device(args.device)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}; use a new directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_id = fingerprint(config)
    write_json(args.output_dir / "config.json", config)
    write_json(args.output_dir / "environment.json", environment(device))
    trainval, trainval_eval = load_trainval(args)
    # Pinned torchvision exposes the aligned labels and image paths here.
    labels = [int(y) for y in trainval._labels]
    train_indices, val_indices = stratified_train_validation_split(labels, args.validation_fraction, args.split_seed)
    selected = stratified_fraction(train_indices, labels, args.train_fraction, args.split_seed + 1)
    identity = [(p.stem, y) for p, y in zip(trainval._images, labels)]
    split = {"dataset_id": fingerprint(identity), "training_indices": selected, "validation_indices": val_indices,
             "training_image_ids": [identity[i][0] for i in selected],
             "validation_image_ids": [identity[i][0] for i in val_indices]}
    split_id = fingerprint(split)
    split["split_id"] = split_id
    write_json(args.output_dir / "split.json", split)
    train_loader = make_loader(Subset(trainval, selected), args, device, shuffle=True)
    train_eval_loader = make_loader(Subset(trainval_eval, selected), args, device)
    val_loader = make_loader(Subset(trainval_eval, val_indices), args, device)
    # Reset explicitly so each strategy receives exactly the same head for this seed.
    seed_everything(args.seed)
    model = make_model(args.strategy, device, pretrained=not args.smoke_test)
    optimizer = make_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score, best_epoch, best_state = (-1.0, float("-inf")), 0, None
    history, training_seconds, validation_seconds = [], 0.0, 0.0
    synchronize(device)
    loop_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        started = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, device,
                                                    args.strategy, args.batchnorm)
        synchronize(device)
        train_seconds = time.perf_counter() - started
        training_seconds += train_seconds
        started = time.perf_counter()
        validation, _, _ = evaluate(model, val_loader, device)
        synchronize(device)
        val_seconds = time.perf_counter() - started
        validation_seconds += val_seconds
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"],
                        "validation_macro_f1": validation["macro_f1"], "head_lr": optimizer.param_groups[0]["lr"],
                        "train_seconds": train_seconds, "validation_seconds": val_seconds})
        print(f"{args.strategy} epoch {epoch}/{args.epochs}: train={train_accuracy:.4f}, "
              f"val={validation['accuracy']:.4f}", flush=True)
        score = (validation["accuracy"], -validation["loss"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scheduler.step()
    synchronize(device)
    loop_seconds = time.perf_counter() - loop_start
    model.load_state_dict(best_state)
    checkpoint = {"model_state": best_state, "config_id": config_id,
                  "classes": list(trainval.classes), "best_epoch": best_epoch}
    torch.save(checkpoint, args.output_dir / "best_model.pt")
    train_metrics, _, _ = evaluate(model, train_eval_loader, device)
    validation, _, _ = evaluate(model, val_loader, device)
    metrics = {"schema_version": 1, "config_id": config_id, "split_id": split_id,
               "dataset_id": split["dataset_id"], "synthetic": args.smoke_test,
               "strategy": args.strategy, "train_fraction": args.train_fraction, "seed": args.seed,
               "split_seed": args.split_seed, "best_epoch": best_epoch, "epochs_requested": args.epochs,
               "training_examples": len(selected), "validation_examples": len(val_indices),
               "training_time_seconds": training_seconds, "validation_time_seconds": validation_seconds,
               "training_loop_seconds": loop_seconds, "device": str(device),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "total_parameters": sum(p.numel() for p in model.parameters()),
               "train_accuracy": train_metrics["accuracy"], "validation_accuracy": validation["accuracy"],
               "validation_macro_f1": validation["macro_f1"], "validation_loss": validation["loss"],
               "train_validation_gap": train_metrics["accuracy"] - validation["accuracy"]}
    write_csv(args.output_dir / "history.csv", history)
    plot_history(args.output_dir / "learning_curves.png", history)
    # A metrics file is the completion marker, written after all training artifacts.
    write_json(args.output_dir / "metrics.json", metrics)
    if args.evaluate_test:
        metrics = evaluate_run(args.output_dir, args.device)
    print(f"Completed: {args.output_dir.resolve()}", flush=True)
    return metrics


if __name__ == "__main__":
    main()

"""Evaluate fixed checkpoints after validation decisions."""
import argparse
from pathlib import Path
from train import evaluate_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path)
    group.add_argument("--results-dir", type=Path)
    p.add_argument("--data-dir", type=Path, help="Override dataset path when moving between computers")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    a = p.parse_args()
    folders = [a.run_dir] if a.run_dir else sorted(path.parent for path in a.results_dir.rglob("metrics.json"))
    if not folders:
        p.error("No completed training runs found")
    for folder in folders:
        metrics = evaluate_run(folder, a.device, a.data_dir)
        print(f"{folder.name}: test accuracy={metrics['test_accuracy']:.4f}, macro F1={metrics['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()

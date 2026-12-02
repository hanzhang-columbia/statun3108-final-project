"""Aggregate runs and compute paired differences across training seeds."""
from __future__ import annotations
import argparse
import csv
import itertools
import statistics
from collections import defaultdict
from pathlib import Path
from experiment_utils import fingerprint, read_json

METRICS = ("validation_accuracy", "validation_macro_f1", "test_accuracy", "test_macro_f1",
           "training_time_seconds", "training_loop_seconds", "trainable_parameters",
           "train_validation_gap", "generalization_gap")


def write_csv(path, rows):
    if not rows:
        if path.exists():
            path.unlink()
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root, include_synthetic=False):
    runs, seen = [], set()
    excluded = {"strategy", "train_fraction", "seed", "output_dir", "evaluate_test"}
    protocol = None
    for path in sorted(root.rglob("metrics.json")):
        row = read_json(path)
        if row.get("schema_version") != 1:
            raise ValueError(f"Unsupported metrics schema: {path}")
        if row["synthetic"] and not include_synthetic:
            raise ValueError("Synthetic outputs are QA only; pass --include-synthetic to inspect them")
        config = read_json(path.parent / "config.json")
        if fingerprint(config) != row["config_id"]:
            raise ValueError(f"Configuration hash mismatch: {path}")
        current = {k: v for k, v in config.items() if k not in excluded}
        current["actual_device"] = row["device"]
        current["synthetic"] = row["synthetic"]
        env = read_json(path.parent / "environment.json")
        for key in ("torch", "torchvision", "numpy", "platform", "device_name", "code_sha256"):
            current[key] = env[key]
        if protocol is not None and current != protocol:
            raise ValueError("Mixed protocols or hardware. Summarize each suite separately.")
        protocol = current
        identity = (row["strategy"], row["train_fraction"], row["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate strategy/fraction/seed: {identity}")
        seen.add(identity)
        row["run_dir"] = str(path.parent)
        runs.append(row)
    if not runs:
        raise ValueError("No completed runs found")
    for fraction in {r["train_fraction"] for r in runs}:
        subset = [r for r in runs if r["train_fraction"] == fraction]
        if len({r["split_id"] for r in subset}) != 1:
            raise ValueError(f"Unpaired data splits at fraction {fraction}")
    if len({r["test_dataset_id"] for r in runs if "test_dataset_id" in r}) > 1:
        raise ValueError("Test dataset identities differ")
    return runs


def aggregate(runs):
    groups = defaultdict(list)
    for row in runs:
        groups[(row["strategy"], row["train_fraction"])].append(row)
    summaries = []
    for (strategy, fraction), group in sorted(groups.items()):
        summary = {"strategy": strategy, "train_fraction": fraction, "n_seeds": len(group),
                   "synthetic": group[0]["synthetic"], "training_examples": group[0]["training_examples"]}
        for metric in METRICS:
            values = [row[metric] for row in group if metric in row]
            if values:
                summary[metric + "_n"] = len(values)
                summary[metric + "_mean"] = statistics.mean(values)
                summary[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def paired_differences(runs):
    from scipy.stats import t
    groups = defaultdict(dict)
    for row in runs:
        groups[(row["train_fraction"], row["strategy"])][row["seed"]] = row
    rows = []
    for fraction in sorted({r["train_fraction"] for r in runs}):
        strategies = sorted(s for f, s in groups if f == fraction)
        for left, right in itertools.combinations(strategies, 2):
            a, b = groups[(fraction, left)], groups[(fraction, right)]
            seeds = sorted(a.keys() & b.keys())
            for metric in ("validation_accuracy", "test_accuracy", "test_macro_f1"):
                differences = [b[s][metric] - a[s][metric] for s in seeds if metric in a[s] and metric in b[s]]
                if not differences:
                    continue
                n = len(differences)
                mean = statistics.mean(differences)
                sd = statistics.stdev(differences) if n > 1 else None
                margin = float(t.ppf(0.975, n - 1)) * sd / n**0.5 if n > 1 else None
                rows.append({"train_fraction": fraction, "strategy_a": left, "strategy_b": right,
                             "metric": metric, "n_pairs": n, "n_unpaired": len(a.keys() ^ b.keys()),
                             "mean_b_minus_a": mean, "std_difference": sd,
                             "ci95_low": mean - margin if margin is not None else None,
                             "ci95_high": mean + margin if margin is not None else None,
                             "interval_scope": "training seed variation conditional on this fixed data split"})
    return rows


def plot_summaries(path, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["validation_accuracy"]
    if any("test_accuracy_mean" in row for row in summaries):
        metrics += ["test_accuracy", "test_macro_f1"]
    metrics += ["training_time_seconds"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for strategy in sorted({r["strategy"] for r in summaries}):
            rows = sorted([r for r in summaries if r["strategy"] == strategy and metric + "_mean" in r],
                          key=lambda r: r["train_fraction"])
            ax.errorbar([r["train_fraction"] * 100 for r in rows], [r[metric + "_mean"] for r in rows],
                        yerr=[r[metric + "_std"] or 0 for r in rows], marker="o", capsize=3,
                        label=strategy.replace("_", " "))
        ax.set(xlabel="Available training data (%)", ylabel=metric.replace("_", " "), xticks=[20, 50, 100])
        if "accuracy" in metric or "f1" in metric:
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("SYNTHETIC QA ONLY" if summaries[0]["synthetic"] else "Transfer learning comparison (error bars: seed SD)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--include-synthetic", action="store_true")
    a = p.parse_args(argv)
    runs = load_runs(a.results_dir, a.include_synthetic)
    output = a.output_dir or a.results_dir / "summary"
    output.mkdir(parents=True, exist_ok=True)
    summary = aggregate(runs)
    write_csv(output / "runs.csv", runs)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_differences.csv", paired_differences(runs))
    write_latex_table(output / "results_table.tex", summary)
    plot_summaries(output / "comparison.png", summary)
    for row in summary:
        print(f"{row['strategy']:24s} {row['train_fraction']:4.0%} n={row['n_seeds']} "
              f"validation={row['validation_accuracy_mean']:.4f}")
    print("Report means and sample SD; inspect per-metric n for incomplete test evaluation.")
    print("Paired t intervals are exploratory, unadjusted, conditional on a fixed split; n=3 is weak evidence.")
    print(f"Summary: {output.resolve()}")


def write_latex_table(path, summaries):
    names = {"feature_extraction": "Feature extraction", "partial_fine_tuning": "Partial fine tuning",
             "full_fine_tuning": "Full fine tuning"}
    def cell(row, metric, scale=1):
        if metric + "_mean" not in row:
            return "Pending"
        mean = row[metric + "_mean"] * scale
        sd = row[metric + "_std"]
        return f"${mean:.2f} \\pm {sd * scale:.2f}$" if sd is not None else f"${mean:.2f}$"
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Strategy & Data & Seeds & Val acc (\%) & Test acc (\%) & Test F1 (\%) \\", r"\midrule"]
    for row in summaries:
        lines.append(f"{names[row['strategy']]} & {row['train_fraction']:.0%}".replace("%", r"\%")
                     + f" & {row['n_seeds']} & {cell(row, 'validation_accuracy', 100)}"
                     + f" & {cell(row, 'test_accuracy', 100)} & {cell(row, 'test_macro_f1', 100)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

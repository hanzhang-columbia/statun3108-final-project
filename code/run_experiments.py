"""Plan or execute the prespecified strategy x data fraction x seed grid."""
from __future__ import annotations
import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from experiment_utils import STRATEGIES, fingerprint, read_json, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("results/main"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    p.add_argument("--fractions", nargs="+", type=float, default=[0.2, 0.5, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batchnorm", choices=("frozen", "trainable"), default="frozen")
    p.add_argument("--validation-fraction", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--execute", action="store_true", help="Without this flag, only print commands")
    a = p.parse_args(argv)
    for name in ("strategies", "fractions", "seeds"):
        if len(set(getattr(a, name))) != len(getattr(a, name)):
            p.error(f"Duplicate {name} are not allowed")
    if not all(0 < f <= 1 for f in a.fractions):
        p.error("Fractions must be in (0, 1]")
    root = a.results_dir.resolve()
    code = Path(__file__).resolve().parent
    commands = []
    for fraction in a.fractions:
        for seed in a.seeds:
            for strategy in a.strategies:
                folder = root / f"{strategy}_fraction_{fraction:g}_seed_{seed}"
                cmd = [sys.executable, str(code / "train.py"), "--strategy", strategy,
                       "--train-fraction", str(fraction), "--seed", str(seed),
                       "--data-dir", str(a.data_dir.resolve()), "--output-dir", str(folder)]
                for key in ("epochs", "batch_size", "head_lr", "backbone_lr", "weight_decay", "batchnorm",
                            "validation_fraction", "split_seed", "num_workers", "num_threads", "device"):
                    cmd += ["--" + key.replace("_", "-"), str(getattr(a, key))]
                for key in ("no_download", "smoke_test"):
                    if getattr(a, key):
                        cmd.append("--" + key.replace("_", "-"))
                commands.append(cmd)
    print(f"{'Executing' if a.execute else 'Planning'} {len(commands)} runs. Test evaluation is separate.")
    if not a.execute:
        for cmd in commands:
            print(shlex.join(cmd))
        return
    root.mkdir(parents=True, exist_ok=True)
    plan = {"commands": commands, "code_id": fingerprint({p.name: p.read_text() for p in code.glob("*.py")})}
    manifest = root / "plan.json"
    if manifest.exists() and read_json(manifest) != plan:
        raise ValueError("Protocol, code, or environment path changed. Use a new results directory.")
    write_json(manifest, plan)
    for cmd in commands:
        folder = Path(cmd[cmd.index("--output-dir") + 1])
        if (folder / "metrics.json").exists():
            from train import parse_args
            expected = {k: str(v.resolve()) if isinstance(v, Path) else v
                        for k, v in vars(parse_args(cmd[2:])).items()}
            metrics = read_json(folder / "metrics.json")
            if read_json(folder / "config.json") != expected or metrics["config_id"] != fingerprint(expected):
                raise ValueError(f"Completed run has a mismatched config: {folder}")
            if not (folder / "best_model.pt").is_file():
                raise FileNotFoundError(f"Missing checkpoint: {folder}")
            print(f"Skipping completed run: {folder.name}", flush=True)
            continue
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f"Incomplete run: {folder}. Move this folder aside before retrying.")
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

"""Scientific correctness checks; no downloads or external services."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from experiment_utils import (macro_f1, stratified_fraction,
                              stratified_train_validation_split)
from train import (NUM_CLASSES, make_model, make_optimizer, parse_args,
                   seed_everything, set_training_mode, train_one_epoch,
                   load_trainval, load_test)
from summarize_results import aggregate, paired_differences


class DataTests(unittest.TestCase):
    def test_torchvision_local_dataset_layout_and_preprocessing(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "oxford-iiit-pet"
            (root / "images").mkdir(parents=True)
            (root / "annotations" / "trimaps").mkdir(parents=True)
            train_lines, test_lines = [], []
            for label in range(37):
                for sample in range(3):
                    image_id = f"breed_{label:02d}_{sample}"
                    Image.new("RGB", (240, 260), color=(label * 5, sample * 60, 100)).save(root / "images" / (image_id + ".jpg"))
                    line = f"{image_id} {label + 1} 1 {label + 1}\n"
                    (train_lines if sample < 2 else test_lines).append(line)
            (root / "annotations" / "trainval.txt").write_text("".join(train_lines))
            (root / "annotations" / "test.txt").write_text("".join(test_lines))
            args = parse_args(["--data-dir", directory, "--no-download"])
            training, validation = load_trainval(args)
            test = load_test({"smoke_test": False, "data_dir": directory})
            self.assertEqual(len(training), 74)
            self.assertEqual(len(test), 37)
            self.assertEqual(training.classes, test.classes)
            self.assertEqual(tuple(training[0][0].shape), (3, 224, 224))
            self.assertTrue(torch.equal(validation[0][0], validation[0][0]))
            self.assertEqual(training._labels, validation._labels)
            self.assertFalse(set(training._images) & set(test._images))

    def test_disjoint_stratified_and_nested(self):
        labels = [i // 100 for i in range(3700)]
        train, val = stratified_train_validation_split(labels, 0.15, 42)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(range(3700)))
        self.assertEqual({labels[i] for i in val}, set(range(37)))
        small = stratified_fraction(train, labels, 0.2, 43)
        medium = stratified_fraction(train, labels, 0.5, 43)
        full = stratified_fraction(train, labels, 1.0, 43)
        self.assertLess(set(small), set(medium))
        self.assertLess(set(medium), set(full))
        self.assertEqual((train, val), stratified_train_validation_split(labels, 0.15, 42))

    def test_invalid_data_is_rejected(self):
        with self.assertRaises(ValueError):
            stratified_train_validation_split([0, 1, 1], 0.15, 42)
        with self.assertRaises(ValueError):
            stratified_fraction([0, 1], [0, 1], 0, 42)

    def test_macro_f1_known_counts_and_missing_class(self):
        self.assertAlmostEqual(macro_f1([[8, 2], [1, 9]]), (16 / 19 + 18 / 21) / 2)
        self.assertEqual(macro_f1([[3, 0], [0, 0]]), 0.5)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_trainable_layers_and_identical_initialization(self):
        initial_heads = []
        counts = []
        for strategy in ("feature_extraction", "partial_fine_tuning", "full_fine_tuning"):
            seed_everything(42)
            model = make_model(strategy, torch.device("cpu"), pretrained=False)
            initial_heads.append(model.fc.weight.detach().clone())
            counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
            for name, parameter in model.named_parameters():
                expected = name.startswith("fc.") or strategy == "full_fine_tuning" or (
                    strategy == "partial_fine_tuning" and name.startswith("layer4."))
                self.assertEqual(parameter.requires_grad, expected)
        self.assertTrue(torch.equal(initial_heads[0], initial_heads[1]))
        self.assertTrue(torch.equal(initial_heads[1], initial_heads[2]))
        self.assertEqual(counts[0], 513 * NUM_CLASSES)
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_frozen_weights_and_bn_statistics_survive_optimizer_step(self):
        for strategy in ("feature_extraction", "partial_fine_tuning", "full_fine_tuning"):
            seed_everything(42)
            device = torch.device("cpu")
            model = make_model(strategy, device, pretrained=False)
            state = copy.deepcopy(model.state_dict())
            args = parse_args(["--strategy", strategy])
            optimizer = make_optimizer(model, args)
            loader = DataLoader(TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([0, 1])), batch_size=2)
            train_one_epoch(model, loader, optimizer, device, strategy, "frozen")
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    self.assertTrue(torch.equal(state[name], parameter.detach()), name)
            for name, value in model.state_dict().items():
                if "running_" in name or "num_batches_tracked" in name:
                    self.assertTrue(torch.equal(state[name], value), name)
            self.assertFalse(torch.equal(state["fc.weight"], model.fc.weight.detach()))

    def test_partial_bn_mode_never_updates_early_layers(self):
        model = make_model("partial_fine_tuning", torch.device("cpu"), pretrained=False)
        set_training_mode(model, "partial_fine_tuning", "trainable")
        self.assertFalse(model.bn1.training)
        self.assertFalse(model.layer3[0].bn1.training)
        self.assertTrue(model.layer4[0].bn1.training)
        set_training_mode(model, "partial_fine_tuning", "frozen")
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d)))


class StatisticsTests(unittest.TestCase):
    def test_paired_differences_use_seed_alignment(self):
        rows = []
        for seed, left, right in [(43, 0.6, 0.62), (42, 0.5, 0.51), (44, 0.7, 0.73)]:
            for strategy, value in [("a", left), ("b", right)]:
                rows.append(dict(seed=seed, strategy=strategy, train_fraction=0.2, validation_accuracy=value))
        result = paired_differences(rows)[0]
        self.assertAlmostEqual(result["mean_b_minus_a"], 0.02)
        self.assertAlmostEqual(result["std_difference"], 0.01)
        self.assertAlmostEqual(result["ci95_low"], 0.02 - 4.3026527299 * 0.01 / 3**0.5)
        self.assertEqual(result["n_pairs"], 3)

    def test_single_seed_has_no_estimated_sd(self):
        rows = [dict(seed=42, strategy="a", train_fraction=0.2, synthetic=False,
                     training_examples=10, validation_accuracy=0.5)]
        result = aggregate(rows)[0]
        self.assertIsNone(result["validation_accuracy_std"])
        self.assertEqual(result["validation_accuracy_n"], 1)


if __name__ == "__main__":
    unittest.main()

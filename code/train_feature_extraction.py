"""Backward-compatible entry point for the frozen-feature baseline."""
import sys
from train import main

if __name__ == "__main__":
    main(["--strategy", "feature_extraction", *sys.argv[1:]])

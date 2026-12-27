"""Regenerate the synthetic datasets (gitignored .npy files) from the PPMs."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import load_or_generate

if __name__ == "__main__":
    for name in ["ctcf", "sp1"]:
        X, y = load_or_generate(name)
        print(name, X.shape, y.shape, "positive fraction", float(y.mean()))

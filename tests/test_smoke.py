import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import generate_synthetic, split_train_val_test

ROOT = os.path.join(os.path.dirname(__file__), "..")

def test_synthetic_generation_deterministic():
    ppm = np.load(os.path.join(ROOT, "data", "ctcf_ppm.npy"))
    X1, y1 = generate_synthetic(ppm, seed=42, n_per_class=20)
    X2, y2 = generate_synthetic(ppm, seed=42, n_per_class=20)
    assert X1.shape == (40, 100, 4) and np.array_equal(X1, X2) and np.array_equal(y1, y2)

def test_split_sizes_and_disjoint():
    X = np.zeros((4000, 100, 4)); y = np.zeros(4000)
    train, val, test = split_train_val_test(X, y)
    assert (len(train), len(val), len(test)) == (2560, 640, 800)
    assert len(set(train) & set(test)) == 0 and len(set(val) & set(test)) == 0

def test_metrics_file():
    m = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
    assert m["phase4_conv_filter_test_accuracy"] == 0.9775
    assert m["ctcf_pytorch"]["selected_seed"] == 13

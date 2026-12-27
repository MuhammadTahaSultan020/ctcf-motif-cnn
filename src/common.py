"""Shared helpers: synthetic data generation and the one-filter CNN."""
import os
import numpy as np

BASES = ["A", "C", "G", "T"]
DATA = os.path.join(os.path.dirname(__file__), "..", "data")

def generate_synthetic(ppm, seed=42, n_per_class=2000, seq_length=100):
    """Embed motif instances sampled from `ppm` in random background.

    Positives contain one sampled motif instance at a random position;
    negatives are uniform random background. Deterministic for a seed.
    """
    def sample_motif():
        return "".join(np.random.choice(BASES, p=ppm[:, pos]) for pos in range(ppm.shape[1]))
    def background(length):
        return "".join(np.random.choice(BASES, size=length))
    def positive():
        motif = sample_motif()
        insert = np.random.randint(0, seq_length - ppm.shape[1] + 1)
        return background(insert) + motif + background(seq_length - insert - ppm.shape[1])
    np.random.seed(seed)
    seqs = [positive() for _ in range(n_per_class)] + [background(seq_length) for _ in range(n_per_class)]
    mapping = {b: [1.0 if b == x else 0.0 for x in BASES] for b in BASES}
    mapping["N"] = [0.0, 0.0, 0.0, 0.0]
    X = np.array([[mapping[b] for b in s] for s in seqs], dtype=np.float32)
    y = np.concatenate([np.ones(n_per_class), np.zeros(n_per_class)])
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]

def load_or_generate(name):
    """Load synthetic arrays, regenerating them if absent (they are gitignored)."""
    x_path = os.path.join(DATA, f"{name}_synthetic_X.npy")
    y_path = os.path.join(DATA, f"{name}_synthetic_y.npy")
    if os.path.exists(x_path) and os.path.exists(y_path):
        return np.load(x_path), np.load(y_path)
    ppm = np.load(os.path.join(DATA, f"{name}_ppm.npy"))
    X, y = generate_synthetic(ppm, seed=42)
    np.save(x_path, X); np.save(y_path, y)
    print(f"Regenerated {x_path} {X.shape}")
    return X, y

def split_train_val_test(X, y):
    """Original 80/20 split (seed 42); the 80% is split 80/20 train/val (seed 123).

    The test set is never used for seed or model selection.
    """
    np.random.seed(42)
    idx = np.random.permutation(len(X))
    rest, test = idx[:int(0.8 * len(X))], idx[int(0.8 * len(X)):]
    ridx = np.random.RandomState(123).permutation(len(rest))
    cut = int(0.8 * len(rest))
    return rest[ridx[:cut]], rest[ridx[cut:]], test

def one_hot(seqs):
    mapping = {b: [1.0 if b == x else 0.0 for x in BASES] for b in BASES}
    mapping["N"] = [0.0, 0.0, 0.0, 0.0]
    return np.array([[mapping[b] for b in s.upper()] for s in seqs], dtype=np.float32)

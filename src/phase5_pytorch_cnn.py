"""Phase 5: PyTorch one-filter CNN with validation-based seed selection.

Eight seeds are trained on the training split only; the seed with the
best VALIDATION accuracy is selected, and test accuracy is reported for
that seed plus mean +/- SD across all seeds. (The original version
selected the best seed on the test set, which inflates the headline.)
"""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from common import load_or_generate, split_train_val_test

class MotifNet(nn.Module):
    def __init__(self, filter_length):
        super().__init__()
        self.conv = nn.Conv1d(4, 1, kernel_size=filter_length)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.pool(self.conv(x)).view(x.size(0), -1))

def train_seed(X, y, train, val, test, filter_length, seed, consensus, epochs=800, lr=0.005):
    def tensors(a):
        return (torch.tensor(X[a], dtype=torch.float32).permute(0, 2, 1),
                torch.tensor(y[a], dtype=torch.float32))
    Xtr, ytr = tensors(train); Xva, yva = tensors(val); Xte, yte = tensors(test)
    torch.manual_seed(seed)
    model = MotifNet(filter_length)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCELoss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = crit(model(Xtr).squeeze(), ytr); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        val_acc = float(((model(Xva).squeeze() >= 0.5) == yva).float().mean())
        test_acc = float(((model(Xte).squeeze() >= 0.5) == yte).float().mean())
    weights = model.conv.weight.detach().numpy()[0]
    learned = "".join("ACGT"[i] for i in weights.argmax(axis=0))
    return model, {"seed": seed, "val_accuracy": val_acc, "test_accuracy": test_acc,
                   "consensus": learned,
                   "matches": sum(a == b for a, b in zip(learned, consensus))}

def run(name, filter_length, consensus):
    X, y = load_or_generate(name)
    train, val, test = split_train_val_test(X, y)
    print(f"{name}: train/val/test = {len(train)}/{len(val)}/{len(test)}")
    rows, models = [], {}
    for seed in [0, 1, 7, 13, 21, 42, 99, 123]:
        model, row = train_seed(X, y, train, val, test, filter_length, seed, consensus)
        rows.append(row); models[seed] = model
        print(row)
    best = max(rows, key=lambda r: r["val_accuracy"])
    out = {"rows": rows, "selected_by_validation": best,
           "val_mean": float(np.mean([r["val_accuracy"] for r in rows])),
           "val_sd": float(np.std([r["val_accuracy"] for r in rows], ddof=1)),
           "test_mean": float(np.mean([r["test_accuracy"] for r in rows])),
           "test_sd": float(np.std([r["test_accuracy"] for r in rows], ddof=1))}
    print(json.dumps(out, indent=2))
    return out, models[best["seed"]]

if __name__ == "__main__":
    results, best_model = run("ctcf", 19, "TGGCCACCAGGGGGCGCTA")
    os.makedirs("results", exist_ok=True)
    torch.save(best_model.state_dict(), "results/ctcf_selected_model.pt")
    with open("results/ctcf_seed_sweep.json", "w") as fh:
        json.dump(results, fh, indent=2)

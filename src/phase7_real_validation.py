"""Phase 7: score real ENCODE chr9 CTCF sites with the validation-selected model."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import one_hot
from phase5_pytorch_cnn import MotifNet, run

def load_fasta(path):
    seqs, seq = [], ""
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    seqs.append(seq)
                seq = ""
            else:
                seq += line
        if seq:
            seqs.append(seq)
    return seqs

def score(model, seqs):
    model.eval()
    with torch.no_grad():
        X = torch.tensor(one_hot(seqs), dtype=torch.float32).permute(0, 2, 1)
        return model(X).squeeze().numpy()

if __name__ == "__main__":
    if not os.path.exists("data/ctcf_real_sequences.fa"):
        print("Run: python src/download_encode.py first")
        raise SystemExit(1)
    if os.path.exists("results/ctcf_selected_model.pt"):
        model = MotifNet(19)
        model.load_state_dict(torch.load("results/ctcf_selected_model.pt", weights_only=True))
    else:
        _, model = run("ctcf", 19, "TGGCCACCAGGGGGCGCTA")
    positives = load_fasta("data/ctcf_real_sequences.fa")
    scores = score(model, positives)
    print(f"Detected {int((scores >= 0.5).sum())}/{len(scores)} real CTCF sites at threshold 0.5")
    np.save("data/phase8_positive_scores.npy", scores)

"""Phase 8: precision / recall / FPR / AUC on real sites vs random chr9 windows."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from phase7_real_validation import load_fasta, score
from phase5_pytorch_cnn import MotifNet, run
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

if __name__ == "__main__":
    if not os.path.exists("data/ctcf_real_sequences.fa"):
        print("Run: python src/download_encode.py first")
        raise SystemExit(1)
    if os.path.exists("results/ctcf_selected_model.pt"):
        model = MotifNet(19)
        model.load_state_dict(torch.load("results/ctcf_selected_model.pt", weights_only=True))
    else:
        _, model = run("ctcf", 19, "TGGCCACCAGGGGGCGCTA")
    pos_scores = score(model, load_fasta("data/ctcf_real_sequences.fa"))
    neg_scores = score(model, load_fasta("data/negative_control_sequences.fa"))
    np.save("data/phase8_positive_scores.npy", pos_scores)
    np.save("data/phase8_negative_scores.npy", neg_scores)
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    pred = (scores >= 0.5).astype(int)
    metrics = {"tp": int((pos_scores >= 0.5).sum()), "fp": int((neg_scores >= 0.5).sum()),
               "recall": float(recall_score(labels, pred)),
               "fpr": float((neg_scores >= 0.5).mean()),
               "precision": float(precision_score(labels, pred)),
               "f1": float(f1_score(labels, pred)),
               "auc": float(roc_auc_score(labels, scores))}
    print(json.dumps(metrics, indent=2))

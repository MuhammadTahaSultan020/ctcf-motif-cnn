"""Phase 6: same one-filter CNN on SP1 (JASPAR MA0079.1), validation-selected seed."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from phase5_pytorch_cnn import run

if __name__ == "__main__":
    results, _ = run("sp1", 10, "GGGGCGGGGT")
    os.makedirs("results", exist_ok=True)
    with open("results/sp1_seed_sweep.json", "w") as fh:
        json.dump(results, fh, indent=2)

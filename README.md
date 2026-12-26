# CTCF Motif Rediscovery Project

**Author:** Muhammad Taha Sultan — BS Bioinformatics, Quaid-i-Azam University, Islamabad  
[Website](https://muhammadtahasultan020.github.io) · [GitHub profile](https://github.com/MuhammadTahaSultan020)


This is a project where I tried to build a CNN completely from scratch to see if it could rediscover the real CTCF transcription factor binding motif — starting from a single hand-coded neuron all the way up to a PyTorch model tested on real ChIP-seq data.

## What I did

I went phase by phase:

1. Pulled the real CTCF motif from the JASPAR database
2. Generated synthetic DNA sequences with the motif hidden in them
3. Built a single neuron from scratch in NumPy — this capped out around 61-62% accuracy, which taught me a single neuron just can't capture a positional pattern like a motif
4. Built a convolutional filter from scratch instead — accuracy jumped to 97.75%, and the filter's learned pattern matched the real CTCF motif exactly (19/19 positions)
5. Rebuilt the same thing in PyTorch and got basically the same result (97.87%), though the result depended a lot on random seed — 97.87% is the best of eight seeds evaluated on the test set, so read it as a best-seed result, not expected performance from an arbitrary seed
6. Tried the same approach on a different transcription factor (SP1) to check it wasn't a fluke — worked there too
7. Finally tested the model on 500 real CTCF binding sites from actual human chromosome 9 data (from ENCODE), and at a 0.5 threshold it detected 299/500 sites (59.8% recall), while 92/500 negative-control regions also scored positive (18.4% false-positive rate; 76.5% precision; AUC 0.77), even though it was only ever trained on synthetic data

## Folders

- `src/` — the code for each phase
- `data/` — datasets and motif files I generated (the big genome files aren't included here, they're in .gitignore since they're too large for GitHub)
- `results/` — plots

## Setup


```
conda create -n ctcf python=3.11 -y
conda activate ctcf
pip install numpy torch matplotlib scikit-learn pyjaspar
conda install -c bioconda -c conda-forge bedtools -y
```

## Results summary

| Stage | Result |
|---|---|
| Single neuron (NumPy, from scratch) | ~61–62% accuracy |
| Convolutional filter (from scratch) | 97.75% accuracy; learned filter matched the real CTCF motif at 19/19 positions |
| PyTorch CNN rebuild | 97.87% accuracy (seed-sensitive) |
| SP1 generalization test | Same approach worked on a second transcription factor |
| Real ENCODE ChIP-seq sites (500, human chr9) | 59.8% recall, 18.4% FPR, AUC 0.77, despite training only on synthetic data |

## How to run

Phases 1–6 can be rerun from the committed scripts. Phases 7–8 additionally require the chromosome 9 genome, ENCODE CTCF peak file, and extracted positive/negative-control FASTA files, which are not included in this repository.

Run the phase scripts in order from the repository root:

```bash
python src/phase1_jaspar_motif.py
python src/phase2_synthetic_data.py
python src/phase3_single_neuron.py
python src/phase4_conv_filter.py
python src/phase5_pytorch_cnn.py
python src/phase6_sp1_generalization.py
python src/phase7_real_validation.py
python src/phase8_metrics.py
```

---

Part of the bioinformatics portfolio of **Muhammad Taha Sultan** (BS Bioinformatics, Quaid-i-Azam University, Islamabad). More projects: [https://muhammadtahasultan020.github.io](https://muhammadtahasultan020.github.io) · [github.com/MuhammadTahaSultan020](https://github.com/MuhammadTahaSultan020)

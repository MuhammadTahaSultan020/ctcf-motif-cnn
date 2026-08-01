# CTCF Motif Rediscovery Project

This is a project where I tried to build a CNN completely from scratch to see if it could rediscover the real CTCF transcription factor binding motif — starting from a single hand-coded neuron all the way up to a PyTorch model tested on real ChIP-seq data.

## What I did

I went phase by phase:

1. Pulled the real CTCF motif from the JASPAR database
2. Generated synthetic DNA sequences with the motif hidden in them
3. Built a single neuron from scratch in NumPy — this capped out around 61-62% accuracy, which taught me a single neuron just can't capture a positional pattern like a motif
4. Built a convolutional filter from scratch instead — accuracy jumped to 97.75%, and the filter's learned pattern matched the real CTCF motif exactly (19/19 positions)
5. Rebuilt the same thing in PyTorch and got basically the same result (97.87%), though I noticed the result depended a lot on random seed, which was an interesting thing to run into and figure out
6. Tried the same approach on a different transcription factor (SP1) to check it wasn't a fluke — worked there too
7. Finally tested the model on 500 real CTCF binding sites from actual human chromosome 9 data (from ENCODE), and it correctly recognized about 60% of them, even though it was only ever trained on synthetic data

## Folders

- `src/` — the code for each phase
- `data/` — datasets and motif files I generated (the big genome files aren't included here, they're in .gitignore since they're too large for GitHub)
- `results/` — plots
- `reports/` — the write-up for each phase, plus one final compiled report

## Setup


```
conda create -n ctcf python=3.11 -y
conda activate ctcf
pip install numpy torch matplotlib jupyter biopython pyjaspar
conda install -c bioconda -c conda-forge bedtools -y
```

## About

Taha Khan, BS Bioinformatics (2nd year), QAU Islamabad

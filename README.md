# CTCF Motif Rediscovery with a One-Filter CNN

**Author:** Muhammad Taha Sultan — BS Bioinformatics, Quaid-i-Azam University, Islamabad
[Website](https://muhammadtahasultan020.github.io) · [GitHub profile](https://github.com/MuhammadTahaSultan020) · [ORCID](https://orcid.org/0009-0004-8849-6334)

[![CI](https://github.com/MuhammadTahaSultan020/ctcf-motif-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadTahaSultan020/ctcf-motif-cnn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Can a single convolutional filter, trained only on synthetic DNA,
rediscover the real CTCF binding motif — and then recognise real CTCF
binding sites in the human genome? This project builds up from one
hand-coded neuron to a PyTorch CNN and tests it on ENCODE ChIP-seq sites.

![CTCF motif from JASPAR MA0139.1](results/ctcf_motif_logo.png)

## Approach

1. CTCF motif from JASPAR (MA0139.1, 19 bp, consensus `TGGCCACCAGGGGGCGCTA`)
2. Synthetic 100 bp sequences: positives embed a motif instance sampled
   from the position probability matrix; negatives are random background
   (2,000 per class, seed 42)
3. Single neuron from scratch in NumPy
4. One convolutional filter (length 19) from scratch in NumPy
5. Same architecture in PyTorch, 8 seeds, **seed selected on a validation
   split** (train/val/test = 2,560/640/800; the test set is never used
   for selection)
6. Generalisation check on SP1 (JASPAR MA0079.1, 10 bp)
7. Real validation: top 500 chr9 CTCF peaks from ENCODE experiment
   ENCSR000DWE (K562, optimal IDR peaks ENCFF843VHC, GRCh38), scored as
   100 bp summit-centred windows against 500 random chr9 windows

## Results

| Stage | Result |
|---|---|
| Single neuron (NumPy) | 61.50% test accuracy (58.25% with longer/hotter training — it cannot represent a positional motif) |
| Convolutional filter (NumPy, from scratch) | **97.75%** test accuracy; learned consensus matches JASPAR at **19/19** positions |
| PyTorch CNN, 8 seeds | Validation 95.12% ± 2.92%, test 94.58% ± 3.75% (mean ± SD). Validation-selected seed 13: validation 97.81%, **test 97.75%**, consensus 19/19 |
| SP1 PyTorch, 8 seeds | Validation 72.13% ± 1.58%, test 71.83% ± 1.36%. Selected seed 21: validation 73.75%, test 73.00%, consensus 10/10 |
| Real ENCODE chr9 sites (selected model) | **279/500 detected (55.8% recall)**, 11/500 random windows positive (**2.2% FPR**), precision 96.2%, F1 0.706, **AUC 0.919** |
| Real sites, all 8 seeds | Recall 59.4% ± 2.5%, AUC 0.913 ± 0.022 (mean ± SD) |

Seed sensitivity is a real finding here: two of eight CTCF seeds recover
the exact 19/19 consensus, others converge to shifted or partial motifs
with test accuracy as low as 86.13%. Reporting only the best seed (as an
earlier version of this README did, selected on the test set) overstates
expected performance; the mean ± SD above is the honest summary. SP1 is
much harder than CTCF for a single filter because its 10 bp GC-rich
motif occurs by chance in random background far more often.

![Learned convolutional filter](results/phase4_learned_filter.png)
![Seed sweep: validation vs test accuracy](results/seed_sweep.png)
![Real ENCODE validation](results/real_validation.png)

Full numbers: [`results/metrics.json`](results/metrics.json),
[`results/seed_sweep.csv`](results/seed_sweep.csv),
[`results/real_validation_by_seed.csv`](results/real_validation_by_seed.csv).

### Note on the earlier real-validation numbers

An earlier run scored ~800–1,000 bp shuffled peak regions (full-length
scan) and found 299/500 detected with a 92/500 (18.4%) false-positive
rate, 76.5% precision and AUC 0.772. Those numbers were verified from
the committed score files and are kept in `results/metrics.json` as
`historical_phase8_long_window`. The current protocol uses matched
100 bp windows for positives and negatives, which is the fairer
comparison and gives the AUC 0.919 result above. The original ENCODE
file accession was not recorded, so the current run uses the documented
ENCFF843VHC file; treat the two protocols as different experiments.

## Limitations

- Synthetic positives are sampled from the same motif model the filter
  is asked to rediscover; this tests learnability, not de novo discovery
  from raw ChIP-seq.
- One filter cannot model CTCF's variable spacing, flanking preferences
  or chromatin context, which caps real-site recall around 56–63%.
- Random chr9 windows are an easy negative set; precision against
  harder negatives (e.g. other TF peaks) would be lower.

## How to run

```bash
pip install -r requirements.txt     # pinned versions used for the results above
python src/phase1_jaspar_motif.py   # JASPAR motif -> data/ctcf_ppm.npy, logo
python src/phase2_synthetic_data.py # synthetic dataset (gitignored, regenerable)
python src/phase3_single_neuron.py
python src/phase4_conv_filter.py
python src/regenerate_data.py       # ensures CTCF + SP1 synthetic arrays exist
python src/phase5_pytorch_cnn.py    # 8 seeds, validation-selected, saves selected model
python src/phase6_sp1_generalization.py
python src/download_encode.py       # ENCODE peaks + chr9 -> 100 bp FASTAs
python src/phase7_real_validation.py
python src/phase8_metrics.py
```

Smoke tests: `python -m pytest tests/ -q`

## Repository structure

```text
src/common.py                    synthetic generation, splits, one-hot encoding
src/regenerate_data.py           rebuild gitignored synthetic .npy arrays
src/phase1_jaspar_motif.py       JASPAR CTCF motif
src/phase2_synthetic_data.py     synthetic CTCF dataset
src/phase3_single_neuron.py      single neuron from scratch
src/phase4_conv_filter.py        convolutional filter from scratch
src/phase5_pytorch_cnn.py        PyTorch CNN, validation-based seed selection
src/phase6_sp1_generalization.py SP1 generalisation check
src/download_encode.py           ENCODE ENCFF843VHC + UCSC chr9 acquisition
src/phase7_real_validation.py    score real CTCF sites
src/phase8_metrics.py            precision/recall/FPR/AUC
data/                            PPMs, consensus, peak/window BEDs, phase-8 scores
results/                         metrics JSON/CSV and figures
tests/test_smoke.py              generation/split/metrics tests (run in CI)
requirements.txt                 pinned Python dependencies
environment.yml                  conda equivalent (incl. bedtools)
```

Large regenerable arrays (`*_synthetic_*.npy`, ~13 MB each) and
downloaded genome files are gitignored and rebuilt by the scripts above.

## Citation

See [`CITATION.cff`](CITATION.cff). Motifs: JASPAR MA0139.1 (CTCF) and
MA0079.1 (SP1). Real sites: ENCODE ENCSR000DWE / ENCFF843VHC (GRCh38);
genome: UCSC hg38 chr9.

---

Part of the bioinformatics portfolio of **Muhammad Taha Sultan** (BS Bioinformatics, Quaid-i-Azam University, Islamabad). More projects: [https://muhammadtahasultan020.github.io](https://muhammadtahasultan020.github.io) · [github.com/MuhammadTahaSultan020](https://github.com/MuhammadTahaSultan020)

# brain-and-muscle-signals-to-predict-hand-movement

The goal of this project is to use brain and muscle signals to predicts the stage of the hand movement **(resting, reaching, grasping, lifting, and holding)** based on a quarter-second of signals.

We use classical, explainable machine-learning methods (Gaussian classifiers,
k-nearest neighbours, decision trees, a small neural network) and test every
method on each of the 12 participants after training on the other 11.

## Research Questions:

**Q1: Is it better to use the brain signals, the arm signals or both of them?**
We want to check whether we get better results by just using the EEG signals only, EMG signals only or by combining both of them.

**Q2: When can we anticipate the movement?**
Our goal is to determine whether hand movement can be detected earlier by brain signals than by arm signals.

**Q3: Which method works best?**
Classifiers such as LDA, QDA, naive Bayes, k-NN, decision trees, random forests, and small neural networks are among those we wish to compare. Each method is trained on 11 people and tested on the 12th, whom it has never seen. We also examine if PCA enhances the outcomes.

## Dataset:

**WAY-EEG-GAL** (Luciw, Jarocka & Edin, 2014): 12 right-handed participants,
3,936 grasp-and-lift trials (10 series each), 32-channel EEG at 500 Hz and
5-channel EMG at 4 kHz recorded at the same time, with 16 event times per trial

- Source: https://doi.org/10.6084/m9.figshare.988376
- Licence: CC BY 4.0
- Size: about 10.3 GB (12 zip files, one per participant)

> Luciw, M. D., Jarocka, E., & Edin, B. B. (2014). Multi-channel EEG recordings
> during 3,936 grasp and lift trials with varying weight and friction.
> *Scientific Data*, 1, 140047. https://doi.org/10.1038/sdata.2014.47


Luciw MD, Jarocka E, Edin BB. Multi-channel EEG recordings during 3,936 grasp and lift trials with varying weight and friction. Sci Data. 2014 Nov 25;1:140047. doi: 10.1038/sdata.2014.47. PMID: 25977798; PMCID: PMC4365902.

## Setup:
Python 3.13.14
Requires Python 3.11 or newer

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the data

```powershell
python scripts/download_data.py --out-dir <folder for raw data>
```

Downloads the 12 participant zips from Figshare and checks each file's size.
Files that are already complete are skipped, so the command is safe to re-run.
Then set `data_root` in `configs/default.yaml` to the same folder.



## How to run
Run from the repository folder, inside the activated environment.

```powershell
pip install -e .
python scripts/download_data.py data/raw
python scripts/build_features.py data/raw data/features.parquet
python scripts/run_experiments.py --jobs -1
python scripts/make_figures.py
python scripts/analyze_covariance.py
```

`configs/experiments.yaml` sets `data_root: data`, so the scripts read `data/features.parquet`.

## Results
Balanced accuracy on a person the model has never seen (mean of 12 people, guessing = 16.7%):
MLP 54.4, LDA 53.9 (no significant difference, p = 0.68). EEG only 19.2, EMG only 52.6, both 53.9.
All scores are in `results/tables/scores.csv`; figures are in `results/figures/`.

## Repository layout
- `src/graspdecode/`: loading (io), stage labels (labels), windows, features, splits, models, evaluation, plots
- `scripts/`: download, feature building, experiments, figures, covariance analysis
- `tests/`: unit tests on synthetic data (`make_synthetic_features.py` creates it)

## Runtime and hardware
Feature table: about 4 minutes. All 139 experiments: about 75 minutes on 8 CPU cores and 16 GB RAM.

## team
**Suhail Khan** and **Toqa Alshwatreh** (Toronto Metropolitan University, DS8002 Machine
Learning). Individual contributions are listed in the final report.


## license
Code: MIT (see `LICENSE`). The dataset keeps its own CC BY 4.0 licence.
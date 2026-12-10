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
Requires Python 3.11 or newer (tested on Python <exact version from `py --version`>).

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



## how to run
TBD

## results
TBD

## respository layout
TBD

## runtime and hardware
TBD

## team
**Suhail Khan** and **Toqa Alshwatreh** (Toronto Metropolitan University, DS8002 Machine
Learning). Individual contributions are listed in the final report.


## license
Code: MIT (see `LICENSE`). The dataset keeps its own CC BY 4.0 licence.
# SpaTTA

## Label-free personalization of EEG decoders in sensor and cortical space

PyTorch code, the five trained fold models and the per-participant results for the paper (IEEE Transactions on Neural
Systems and Rehabilitation Engineering, submitted).

## Network architecture

![Network architecture](assets/architecture.png)

A trial of a new participant enters a sensor-space encoder after Euclidean alignment and a cortical-space encoder after
the participant's own minimum-norm inverse onto a 1284-point cortical grid shared by all participants. Only two linear
transforms, `T` on the aligned channels and `S` on the 64 virtual cortical channels, are learned for the new participant,
from unlabeled trials by information maximization. The encoders stay frozen.

## Repository

```
spatta/         alignment, head-model inverse, encoders, SpaTTA, training, label-free adaptation
train.py        train on four folds, test on the fifth: no calibration, calibration, label-free adaptation
baselines/      published decoders, foundation models, braindecode and classical decoders, person-specific decoders,
                per-fold tuning
experiments/    encoders alone, adaptation variants, unlabeled-trial budget, channel scales from calibration runs,
                fewer electrodes, calibration as an input transform, cortical relevance, held-back participants
preprocessing/  Cogitate download and cleaning, single trials, individual and template head models, further datasets
analysis/       Tables I-IV and every number in the text from the result files
make_figures.py Figures 2-4 and Supplementary Fig. S6 -> figures/
models/         the five locked fold models of SpaTTA with their SHA-256 checksums
results/        every result file used in the paper, per participant
config/         the cortical grid and the ten held-back participants
scripts/        one shell script per group of runs
```

## Requirements

Python 3.11+ and `pip install -r requirements.txt` (PyTorch, MNE, MOABB, braindecode, pyRiemann).

## Datasets

| Dataset | Task | n |
|---|---|---|
| Cogitate M-EEG, experiment 1 | faces, objects, letters, false fonts | 84 + 10 held back |
| Lee 2019 ERP | P300 speller | 54 |
| Lee 2019 MI | left vs right hand | 54 |
| PhysioNet MI | left vs right hand | 109 |
| Cho 2017 | left vs right hand | 52 |
| BNCI 2014-001 | left vs right hand | 9 |
| ERP CORE N170 | faces, cars, scrambled faces, scrambled cars | 40 |

The further datasets are downloaded through MOABB. `bash scripts/prepare_data.sh` downloads and prepares everything
under `datasets/` (or set `SPATTA_DATA`). Each
participant ends up as `datasets/<dataset>/npy/sub-XXX/{eeg,y,run}.npy` and each head model as
`datasets/<dataset>/fwd/sub-XXX.npz`.

## Usage

```bash
# SpaTTA on Cogitate, five folds: no calibration, calibration, label-free adaptation
python train.py

# another dataset, seed or configuration
python train.py --dataset leeerp
python train.py --seed 1
python train.py --site-split --folds 0,1
python train.py --variant sensor_twin

# the confirmatory test with the locked fold models in models/
python -m experiments.holdback

# every run of the paper
bash scripts/run_all.sh

# tables, numbers and figures from the stored results (no training)
python -m analysis.tables
python -m analysis.statistics
python make_figures.py
```

`train.py` writes `results/<dataset>/<variant>.json` with the balanced accuracy of each participant on the test runs:
`cross` (no calibration, no adaptation), `tta` (sensor transform only), `spatta` (both transforms) and `cal`
(fine-tuned on the labeled calibration runs).

## Results

Balanced accuracy on 84 unseen Cogitate participants (four classes, chance 25%):

| | no calibration | calibrated |
|---|---|---|
| EEGNet | 45.5 | 54.5 |
| CBraMod | 47.9 | 58.4 |
| wide EEGNet + EA | 49.7 | 59.7 |
| CBraMod + EA | 49.2 | 60.2 |
| SpaTTA without label-free adaptation | 50.5 | |
| **SpaTTA** | **54.9** | **61.7** |

On the ten held-back participants, SpaTTA reached 60.4%, against 54.9% for wide EEGNet + EA and 51.7% for
CBraMod + EA. Across the six further datasets it had the best mean rank of 20 decoders.

Calibration as an input transform:

![Calibration gap](figures/fig_gap.png)

Label-free adaptation and fewer electrodes:

![Main results](figures/fig_main_results.png)

Cortical basis of the decisions:

![Cortical relevance](figures/fig_brain.png)

## License

MIT

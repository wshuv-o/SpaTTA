#!/bin/bash
set -e
cd "$(dirname "$0")/.."
DL=EEGSimpleConv,CTNet,EEGNeX,MSVTNet,Deep4Net,EEGInceptionERP,IFNet,EEGITNet

for d in leeerp leemi physionetmi cho2017 bnci2014001 erpcore_n170; do
  python train.py --dataset $d
  python train.py --dataset $d --variant spatta_conformer
  python train.py --dataset $d --variant spatta_deep4
  python -m baselines.published --dataset $d
  python -m baselines.foundation --dataset $d --models cbramod,labram
  python -m baselines.foundation --dataset $d --models cbramod --ea
  python -m baselines.deep --dataset $d --models $DL
done
for d in physionetmi cho2017 bnci2014001; do
  python train.py --dataset $d --seed 1
  python train.py --dataset $d --seed 2
done
python train.py --dataset physionetmi --variant spatta_bd_EEGInceptionERP
python train.py --dataset cho2017 --variant spatta_bd_EEGInceptionERP
python train.py --dataset leemi --variant spatta_bd_CTNet

for d in leeerp leemi; do
  python -m baselines.published --dataset $d --models eegnet_wide --ea-only
  python -m experiments.input_transform split --dataset $d
done

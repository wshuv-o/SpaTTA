#!/bin/bash
set -e
cd "$(dirname "$0")/.."

python train.py
python train.py --seed 1
python train.py --seed 2
python train.py --site-split --folds 0,1
python train.py --variant sensor_twin
python train.py --variant spatta_conformer

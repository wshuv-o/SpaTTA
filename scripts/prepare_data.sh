#!/bin/bash
set -e
cd "$(dirname "$0")/.."
D=${SPATTA_DATA:-datasets}
export MNE_DATA=${MNE_DATA:-$D/mne_data}

python -m preprocessing.download_cogitate --subjects all --dest $D/cogitate/bids
python -m preprocessing.clean_cogitate --bids $D/cogitate/bids --out $D/cogitate/clean
python -m preprocessing.epochs --clean $D/cogitate/clean --out $D/cogitate/npy
python -m preprocessing.head_models individual --dataset cogitate

for d in leeerp leemi physionetmi cho2017 bnci2014001 erpcore_n170; do
  python -m preprocessing.further_datasets $d
  python -m preprocessing.head_models template --dataset $d
done

python -m experiments.normalization --build

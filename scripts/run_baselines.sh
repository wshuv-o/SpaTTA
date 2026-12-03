#!/bin/bash
set -e
cd "$(dirname "$0")/.."

python -m baselines.published
python -m baselines.foundation --models cbramod,labram
python -m baselines.foundation --models cbramod --ea
python -m baselines.person_specific
python -m baselines.deep --folds 0,1,2
python -m baselines.classical --folds 0,1,2

for m in eegnet_wide_ea conformer_ea; do python -m baselines.tuned --model $m; done
python -m baselines.tuned --model cbramod_ea --folds 0,1,2
for m in eegnet_wide_ea cbramod_ea; do
  python -m baselines.tuned --model $m --published
  python -m baselines.tuned --model $m --published --site-split --folds 0,1
done
python -m baselines.tuned --model eegnet_wide_ea --published --eig-thr 1e-3
python -m baselines.tuned --model eegnet_wide_ea --published --eig-thr 1e-1

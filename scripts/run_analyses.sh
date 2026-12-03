#!/bin/bash
set -e
cd "$(dirname "$0")/.."

python -m experiments.encoders
python -m experiments.normalization
python -m experiments.unlabeled_budget
python -m experiments.adaptation_variants
python -m experiments.fewer_electrodes

python -m baselines.published --models eegnet_wide --ea-only
python -m experiments.layerwise_calibration
for m in labeled split unlabeled compare curve adapters predict; do python -m experiments.input_transform $m; done
for m in conformer shallow eegnet; do
  python -m baselines.published --models $m --ea-only
  python -m experiments.input_transform unlabeled --model $m
done

python -m experiments.cortical_relevance relevance
python -m experiments.cortical_relevance masking
python -m experiments.cortical_relevance spread

python -m experiments.holdback

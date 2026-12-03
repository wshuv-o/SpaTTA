#!/bin/bash
set -e
cd "$(dirname "$0")"

bash prepare_data.sh
bash run_main.sh
bash run_baselines.sh
bash run_analyses.sh
bash run_further.sh

cd ..
python -m analysis.tables
python -m analysis.statistics
python make_figures.py

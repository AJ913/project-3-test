#!/usr/bin/env bash
# Reproduce every Stage 2 result from scratch on validation (about 1 minute on 2 cores).
set -e
python src/data.py
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv
python src/keyword_router.py data/splits/val.csv results/val/keyword.csv
python client/accept.py score --gold data/splits/val.csv --pred results/val/keyword.csv --out results/val/keyword.json
python src/baseline.py train
python src/baseline.py probs data/splits/val.csv results/val/baseline_probs.csv
python src/sweep.py baseline
python src/chart.py baseline
python src/baseline.py predict data/splits/val.csv results/val/baseline.csv
python client/accept.py score --gold data/splits/val.csv --pred results/val/baseline.csv --out results/val/baseline.json
python src/errors.py baseline > docs/ERROR_SHEET.csv

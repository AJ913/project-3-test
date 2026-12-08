#!/usr/bin/env bash
# Reproduce every Stage 3 result on validation and field sample A (about 30 seconds on 2 cores).
set -e
python src/neural.py train
python src/loss_chart.py
python src/neural.py probs data/splits/val.csv results/val/neural_probs.csv
python src/sweep.py neural
python src/chart.py neural
python src/neural.py predict data/splits/val.csv results/val/neural.csv
python client/accept.py score --gold data/splits/val.csv --pred results/val/neural.csv --out results/val/neural.json
python src/neural.py predict data/field_a.csv results/field/a_neural.csv
python client/accept.py score --gold data/field_a.csv --pred results/field/a_neural.csv --out results/field/a_neural.json

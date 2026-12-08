#!/usr/bin/env bash
# The neural model with our own hand-written embedding layer (src/neural_own.py).
set -e
python src/neural_own.py train
python src/loss_chart.py neural_own
python src/neural_own.py probs data/splits/val.csv results/val/neural_own_probs.csv
python src/sweep.py neural_own
python src/chart.py neural_own
python src/neural_own.py predict data/splits/val.csv results/val/neural_own.csv
python client/accept.py score --gold data/splits/val.csv --pred results/val/neural_own.csv --out results/val/neural_own.json
python src/neural_own.py predict data/field_a.csv results/field/a_neural_own.csv
python client/accept.py score --gold data/field_a.csv --pred results/field/a_neural_own.csv --out results/field/a_neural_own.json

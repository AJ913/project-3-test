#!/usr/bin/env bash
# Stopword versions of all three models, kept alongside the shipped ones (DEC-011 to DEC-013).
set -e
python src/stopwords.py
python client/accept.py score --gold data/splits/val.csv --pred results/val/baseline_stop_safe.csv --out results/val/baseline_stop_safe.json
python client/accept.py score --gold data/field_a.csv --pred results/field/a_baseline_stop_safe.csv --out results/field/a_baseline_stop_safe.json
for kind in library own; do
  name=neural_stop; [ "$kind" = own ] && name=neural_own_stop
  python src/neural_stopwords.py $kind train
  python src/loss_chart.py $name
  python src/neural_stopwords.py $kind probs data/splits/val.csv results/val/${name}_probs.csv
  python src/sweep.py $name
  python src/chart.py $name
  python src/neural_stopwords.py $kind predict data/splits/val.csv results/val/$name.csv
  python client/accept.py score --gold data/splits/val.csv --pred results/val/$name.csv --out results/val/$name.json
  python src/neural_stopwords.py $kind predict data/field_a.csv results/field/a_$name.csv
  python client/accept.py score --gold data/field_a.csv --pred results/field/a_$name.csv --out results/field/a_$name.json
done

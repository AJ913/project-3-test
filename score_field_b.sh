#!/usr/bin/env bash
# Score field sample B once data/field_b.csv exists (id,text,label_1,label_2,queue). Never used for training.
set -e
python client/accept.py agree --file data/field_b.csv | tee results/field/b_agreement.txt
python src/data.py                                   # drops any training text that is also in field B
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv
python src/keyword_router.py data/field_b.csv results/field/b_keyword.csv
python client/accept.py score --gold data/field_b.csv --pred results/field/b_keyword.csv --out results/field/b_keyword.json
python src/baseline.py predict data/field_b.csv results/field/b_baseline.csv
python client/accept.py score --gold data/field_b.csv --pred results/field/b_baseline.csv --out results/field/b_baseline.json
python src/neural.py predict data/field_b.csv results/field/b_neural.csv
python client/accept.py score --gold data/field_b.csv --pred results/field/b_neural.csv --out results/field/b_neural.json

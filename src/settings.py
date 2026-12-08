"""Every setting that changes a result lives here (src/README.md rule)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
CLIENT = ROOT / "client"
RESULTS = ROOT / "results"

SEED = 42             # fixed seed for the split and the 50-message label read
VAL_FRACTION = 0.15   # share of Banking77 train held out for validation, per intent
AUDIT_SAMPLE = 50     # messages drawn for the label-quality read

# Stage 2 baseline: TF-IDF plus logistic regression (DEC-004)
BASELINE = {
    "ngram_range": (1, 2),     # words and word pairs ("not recognised")
    "min_df": 1,
    "sublinear_tf": True,
    "C": 10.0,                 # inverse regularisation strength
    "max_iter": 2000,
    "target": "intent",        # train on the 77 intents, sum probabilities by queue
    "use_oos_train": True,     # add data/oos_train.csv as an OUT_OF_SCOPE class
}
MODELS = ROOT / "models"
OPERATING_POINT = ROOT / "config" / "operating_point.json"

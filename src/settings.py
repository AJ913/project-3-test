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

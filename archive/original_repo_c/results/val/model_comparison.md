# Validation Model Comparison (n = 2,101: 2,001 Banking77 + 100 CLINC150 OUT_OF_SCOPE)

> Scored by unmodified `client/accept.py score` strictly on `data/splits/val.csv`. Frozen test is sealed until Thursday 10 Dec (`v1-freeze`).

| System | Fraud Misrouted | OOS Auto-Routed | Misroutes (Auto) | Auto-Routed | Cost / 1,000 (Rs) | Val Guide |
|---|---:|---:|---:|---:|---:|---|
| System 1: Bank Keyword Router (`client/keyword_rules.csv`) | 63 / 162 | 2 / 100 | 363 / 1571 (23.1%) | 1571 / 2101 (74.8%) | Rs 69,910 | **FAIL** |
| System 2a: Classical Baseline (Stage 2 Word-Only, Before) | 0 / 162 | 5 / 100 | 31 / 1713 (1.8%) | 1713 / 2101 (81.5%) | Rs 2,806 | **ALL PASS** |
| System 2b: Classical Baseline (Stage 4 Word+Char+OOF, After) | 0 / 162 | 3 / 100 | 25 / 1762 (1.4%) | 1762 / 2101 (83.9%) | Rs 2,412 | **ALL PASS** |
| System 3: PyTorch Neural (`TriageEmbeddingBag`) | 0 / 162 | 3 / 100 | 21 / 1660 (1.3%) | 1660 / 2101 (79.0%) | Rs 2,919 | **ALL PASS** |

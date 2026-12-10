"""Shared deterministic text preprocessing utilities (never run as __main__).

Kept in a dedicated module so joblib/pickle artifacts always resolve
`src.text_utils.clean_text_preserve_negation` cleanly from any CLI entrypoint.
"""

from __future__ import annotations

import re


def clean_text_preserve_negation(text: str) -> str:
    """Lowercase and normalize whitespace while preserving negations & contractions."""
    s = "" if text is None else str(text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s

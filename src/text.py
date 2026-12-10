"""Text normalisation rule, identical to client/accept.py so our repeat and
leak counts agree with the client's scorer: lower-case, replace every
character that is not a-z, 0-9 or a space with a space, collapse spaces."""
import re


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()

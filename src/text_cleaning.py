"""
Text cleaning utilities shared by preprocessing, baseline, and DistilBERT
inference — so a message is cleaned exactly the same way everywhere.
"""
import re
import html
import unicodedata

import contractions

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\-\s()]{7,}\d")
MULTI_SPACE_RE = re.compile(r"\s+")
MULTI_PUNCT_RE = re.compile(r"([!?.]){2,}")
HTML_TAG_RE = re.compile(r"<[^>]+>")
# TREC/CEAS corpora in df.csv replaced digits with these tokens. Real messages
# never contain them, so left alone they become a "this came from corpus X"
# shortcut. Map them back to a plain digit.
ESCAPE_TOKEN_RE = re.compile(r"escapenumber|escapelong", re.IGNORECASE)
# Nazario phishing-corpus collector mailbox, sometimes punctuation-stripped
# ("josemonkeyorg") — a pure source fingerprint.
COLLECTOR_RE = re.compile(r"jose\W{0,3}monkey\W{0,3}org|monkey\.?org", re.IGNORECASE)


def clean_text(text: str, replace_entities: bool = True) -> str:
    """
    Cleans a single raw message.

    replace_entities=True (default): replaces URLs/emails/phone numbers with
    placeholder tokens (<URL>, <EMAIL>, <PHONE>) instead of deleting them.
    This is deliberate: "click <URL> to claim your reward" still carries the
    scam signal, whereas deleting the URL would destroy it. TF-IDF and
    DistilBERT both learn these placeholder tokens as useful features.
    """
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = ESCAPE_TOKEN_RE.sub("0", text)
    text = COLLECTOR_RE.sub(" <EMAIL> ", text)
    text = HTML_TAG_RE.sub(" ", text)

    try:
        text = contractions.fix(text)
    except Exception:
        pass

    if replace_entities:
        text = URL_RE.sub(" <URL> ", text)
        text = EMAIL_RE.sub(" <EMAIL> ", text)
        text = PHONE_RE.sub(" <PHONE> ", text)
    else:
        text = URL_RE.sub(" ", text)
        text = EMAIL_RE.sub(" ", text)
        text = PHONE_RE.sub(" ", text)

    text = MULTI_PUNCT_RE.sub(r"\1", text)   # "!!!!" -> "!"
    text = text.lower()
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def basic_stats(text: str) -> dict:
    """Cheap hand-crafted signals that are useful later for tactic analysis
    (Week 9+) and are free to compute now during preprocessing."""
    if not isinstance(text, str):
        text = ""
    return {
        "char_len": len(text),
        "word_count": len(text.split()),
        "has_url": bool(URL_RE.search(text)),
        "has_email": bool(EMAIL_RE.search(text)),
        "has_phone": bool(PHONE_RE.search(text)),
        "exclaim_count": text.count("!"),
        "upper_ratio": (sum(1 for c in text if c.isupper()) / max(len(text), 1)),
    }

"""
Tactic detection at inference time (proposal Sec 6: stage 2, only for messages
classified as Phish or Spam).

    from tactics import TacticDetector
    det = TacticDetector()
    det.detect("your account is suspended. verify your pin now at <url>")
    -> [{"tactic": "threat", "label": "Threat", "probability": 0.93,
         "evidence": ["suspended"]}, ...]

Uses the model chosen by src/train_tactics.py (models/tactic_model/meta.json):
the TF-IDF + logistic-regression model for most tactics, and the keyword rule
for tactics where the rule scored better in cross-validation. Evidence words
are the rule matches plus the words with the largest positive contribution
in the logistic regression.

    python src/tactics.py "Your account is suspended. Verify your PIN now: bit.ly/x"
"""
import os
import re
import sys
import json

import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from text_cleaning import clean_text
from prepare_tactic_annotation import COMPILED
from explain import STOPWORDS

# placeholder / greeting tokens that carry weight in the model but explain nothing to a user
WEAK_EVIDENCE = {"url", "email", "phone", "dear", "hi", "hello"}

TACTIC_MODEL_DIR = os.path.join(config.MODELS_DIR, "tactic_model")
DISPLAY = {"urgency": "Urgency", "threat": "Threat", "fake_reward": "Fake Reward",
           "impersonation": "Impersonation", "suspicious_link": "Suspicious Link",
           "sensitive_info_request": "Sensitive Information Request"}


class TacticDetector:
    def __init__(self):
        with open(os.path.join(TACTIC_MODEL_DIR, "meta.json")) as f:
            self.meta = json.load(f)
        if self.meta["model"] != "tfidf_lr":
            raise NotImplementedError("TacticDetector currently loads the tfidf_lr model; "
                                      f"meta says {self.meta['model']}")
        self.vec, self.clfs = joblib.load(os.path.join(TACTIC_MODEL_DIR, "tfidf_lr.joblib"))
        self.tactics = self.meta["tactics"]
        self.rule_tactics = set(self.meta.get("rule_tactics", []))
        self.vocab_inv = {i: w for w, i in self.vec.vocabulary_.items()}

    def _model_probs(self, cleaned):
        X = self.vec.transform([cleaned])
        probs = []
        for c in self.clfs:
            probs.append(float(c) if isinstance(c, int) else float(c.predict_proba(X)[0, 1]))
        return X, np.array(probs)

    def _top_words(self, X, j, k=4):
        c = self.clfs[j]
        if isinstance(c, int):
            return []
        row = X.tocoo()
        contrib = [(row.data[n] * c.coef_[0, row.col[n]], self.vocab_inv[row.col[n]])
                   for n in range(row.nnz)]
        contrib = [(v, w) for v, w in contrib if v > 0]
        return [w for v, w in sorted(contrib, reverse=True)[:k]]

    def detect(self, text, already_clean=False, threshold=None):
        cleaned = text if already_clean else clean_text(text)
        # "paypal_inc" -> "paypal inc": TF-IDF and the rules treat "_" as part of a word
        cleaned = cleaned.replace("_", " ")
        thr = self.meta["threshold"] if threshold is None else threshold
        X, probs = self._model_probs(cleaned)
        out = []
        for j, t in enumerate(self.tactics):
            rule_hits = [m.group(0) for m in COMPILED[t].finditer(cleaned)]
            if t in self.rule_tactics:
                present = bool(rule_hits)
                p = max(probs[j], 0.9) if present else min(probs[j], 0.1)
            else:
                p = probs[j]
                present = p >= thr
            if present:
                words = [] if t in self.rule_tactics else self._top_words(X, j, k=6)
                words = [w for w in words
                         if not all(x in STOPWORDS | WEAK_EVIDENCE for x in w.split())]
                evidence = list(dict.fromkeys(rule_hits + words))[:5]
                out.append({"tactic": t, "label": DISPLAY[t], "probability": round(float(p), 3),
                            "evidence": evidence})
        return sorted(out, key=lambda d: -d["probability"])


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Your account is suspended. Verify your PIN now: bit.ly/x"
    for d in TacticDetector().detect(text):
        print(f"{d['label']:32s} p={d['probability']:.2f}  evidence: {', '.join(d['evidence'])}")

"""
Explainability (proposal Sec 7.4 / 13, timeline Weeks 11–12)
============================================================
Word-level explanations of WHY a message got its label, plus the
"suspicious phrases" the proposal's expected output shows (Sec 13).

Methods
  * DistilBERT — Integrated Gradients (Sundararajan et al., 2017; proposal
    ref [8]) via captum, on the embedding layer, baseline = [CLS] [PAD]... [SEP].
  * DistilBERT — SHAP (Lundberg & Lee, 2017; proposal ref [7]), Partition
    explainer with a word-level text masker, on calibrated probabilities.
  * TF-IDF + SVM — linear SHAP (exact for a linear model) on the averaged
    weights of the calibrated LinearSVC.

All three return one score per whitespace word of the CLEANED message
(positive = pushes towards the explained class). Suspicious phrases are
runs of adjacent positively-scored words, ranked by total score.

Use as a library (the Streamlit app in Weeks 13–14 will import this):

    from explain import ScamExplainer
    ex = ScamExplainer()
    r = ex.explain("Your account is suspended. Verify now at bit.ly/x", method="ig")
    r["label"], r["probs"], r["words"], r["scores"], r["phrases"]

or from the command line:

    python src/explain.py "Your account is suspended. Verify now at bit.ly/x"
"""
import os
import re
import sys
import json
import argparse

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from text_cleaning import clean_text

# short function words never start/end a highlighted phrase on their own
STOPWORDS = set("""a an the to of in on at for and or but is are was were be been
this that these those it its i you we they he she me my our your their his her
with from by as so if then than there here do does did have has had will would
can could shall should may might am not no""".split())


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def word_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def suspicious_phrases(words, scores, top_k=5, max_gap=1):
    """Groups adjacent positively-attributed words into phrases.

    A word is 'salient' if its score > 0 and is at least 15% of the largest
    positive score. Up to `max_gap` non-salient words (e.g. 'your') may sit
    inside a phrase. Leading/trailing stopwords are trimmed. Phrases are
    ranked by the sum of their word scores.
    """
    scores = np.asarray(scores, dtype=float)
    pos_max = scores.max() if len(scores) and scores.max() > 0 else 0
    if pos_max <= 0:
        return []
    salient = scores >= 0.15 * pos_max
    phrases, i, n = [], 0, len(words)
    while i < n:
        if not salient[i]:
            i += 1
            continue
        j, gap = i, 0
        k = i + 1
        while k < n and gap <= max_gap:
            if salient[k]:
                j, gap = k, 0
            else:
                gap += 1
            k += 1
        s, e = i, j
        while s < e and words[s].strip(".,!?:;").lower() in STOPWORDS:
            s += 1
        while e > s and words[e].strip(".,!?:;").lower() in STOPWORDS:
            e -= 1
        span_scores = scores[s:e + 1]
        phrases.append({"phrase": " ".join(words[s:e + 1]),
                        "score": float(span_scores[span_scores > 0].sum()),
                        "start_word": int(s), "end_word": int(e)})
        i = j + 1
    phrases.sort(key=lambda p: -p["score"])
    return phrases[:top_k]


class ScamExplainer:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(config.DISTILBERT_MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.DISTILBERT_MODEL_DIR).to(self.device).eval()
        calib = os.path.join(config.DISTILBERT_MODEL_DIR, "calibration.json")
        self.T = json.load(open(calib))["temperature"] if os.path.exists(calib) else 1.0
        self._svm = None
        self._shap_bert = None

    # ------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict_proba(self, texts, batch_size=64):
        """Calibrated DistilBERT probabilities for already-CLEANED texts."""
        texts = [t if t.strip() else "[PAD]" for t in texts]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, padding=True,
                           max_length=config.MAX_SEQ_LENGTH, return_tensors="pt").to(self.device)
            out.append(self.model(**enc).logits.float().cpu().numpy())
        return _softmax(np.concatenate(out) / self.T)

    # ------------------------------------------------- Integrated Gradients
    def integrated_gradients(self, cleaned, target=None, n_steps=300):
        # 300 steps: mean |completeness delta| ~0.005 (0.33 at 50 steps, 0.012 at 200)
        from captum.attr import LayerIntegratedGradients
        enc = self.tok(cleaned, truncation=True, max_length=config.MAX_SEQ_LENGTH,
                       return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        baseline = torch.full_like(ids, self.tok.pad_token_id)
        baseline[0, 0], baseline[0, -1] = self.tok.cls_token_id, self.tok.sep_token_id

        def fwd(input_ids, attention_mask):
            return torch.softmax(self.model(input_ids=input_ids,
                                            attention_mask=attention_mask).logits.float() / self.T, -1)

        if target is None:
            target = int(fwd(ids, mask).argmax(-1).item())
        lig = LayerIntegratedGradients(fwd, self.model.distilbert.embeddings)
        attr, delta = lig.attribute(ids, baselines=baseline, additional_forward_args=(mask,),
                                    target=target, n_steps=n_steps, internal_batch_size=25,
                                    return_convergence_delta=True)
        tok_scores = attr.sum(-1)[0].detach().float().cpu().numpy()

        # aggregate word-piece scores to whitespace words via character offsets
        spans = word_spans(cleaned)
        scores = np.zeros(len(spans))
        w = 0
        for (s, e), sc in zip(offsets, tok_scores):
            if e == 0:          # special tokens
                continue
            while w < len(spans) and spans[w][1] <= s:
                w += 1
            if w < len(spans):
                scores[w] += sc
        # words cut off by truncation get no score
        return target, scores, float(delta.abs().item())

    # ------------------------------------------------------------- SHAP
    def shap_bert(self, cleaned, target=None, max_evals=500):
        import shap
        if self._shap_bert is None:
            masker = shap.maskers.Text(r"\s+")
            self._shap_bert = shap.Explainer(self.predict_proba, masker,
                                             output_names=[config.ID2LABEL[i] for i in range(3)])
        sv = self._shap_bert([cleaned], max_evals=max_evals, silent=True)
        if target is None:
            target = int(self.predict_proba([cleaned])[0].argmax())
        return target, np.asarray(sv.values[0][:, target], dtype=float)

    # ------------------------------------------------- SVM linear SHAP
    def _load_svm(self):
        if self._svm is None:
            vec = joblib.load(os.path.join(config.BASELINE_MODEL_DIR, "vectorizer.joblib"))
            clf = joblib.load(os.path.join(config.BASELINE_MODEL_DIR, "svm_model.joblib"))
            coef = np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
            import pandas as pd
            bg = vec.transform(pd.read_csv(config.TRAIN_CSV, usecols=["text"])["text"]
                               .dropna().sample(2000, random_state=config.RANDOM_SEED))
            mean = np.asarray(bg.mean(axis=0)).ravel()
            self._svm = (vec, clf, coef, mean)
        return self._svm

    def shap_svm(self, cleaned, target=None):
        """Exact linear SHAP: phi_j = w_cj * (x_j - E[x_j]), then features are
        spread over the words that produced them (bigrams split evenly)."""
        vec, clf, coef, mean = self._load_svm()
        x = vec.transform([cleaned])
        if target is None:
            target = int(clf.predict_proba(x)[0].argmax())
        phi = coef[target] * (x.toarray().ravel() - mean)
        vocab = vec.vocabulary_
        analyzer = vec.build_analyzer()
        spans = word_spans(cleaned)
        words = [cleaned[s:e] for s, e in spans]
        # token -> word index (sklearn's tokenizer drops punctuation, so match per word)
        tok_re = re.compile(vec.token_pattern)
        word_of_tok = []
        for wi, wtxt in enumerate(words):
            for t in tok_re.findall(wtxt.lower()):
                word_of_tok.append(wi)
        unigrams = [t for t in analyzer(cleaned) if " " not in t]
        scores = np.zeros(len(words))
        toks = tok_re.findall(cleaned.lower())
        # unigrams
        seen = set()
        for i, t in enumerate(toks):
            if t in vocab and t not in seen:
                idxs = [k for k, tt in enumerate(toks) if tt == t]
                for k in idxs:
                    scores[word_of_tok[k]] += phi[vocab[t]] / len(idxs)
                seen.add(t)
        # bigrams
        seen = set()
        for i in range(len(toks) - 1):
            bg = toks[i] + " " + toks[i + 1]
            if bg in vocab and bg not in seen:
                idxs = [k for k in range(len(toks) - 1) if toks[k] + " " + toks[k + 1] == bg]
                for k in idxs:
                    share = phi[vocab[bg]] / len(idxs) / 2
                    scores[word_of_tok[k]] += share
                    scores[word_of_tok[k + 1]] += share
                seen.add(bg)
        del unigrams
        return target, scores, clf.predict_proba(x)[0]

    # ------------------------------------------------------------ main API
    def explain(self, text, method="ig", already_clean=False, top_k=5):
        cleaned = text if already_clean else clean_text(text)
        words = [cleaned[s:e] for s, e in word_spans(cleaned)]
        result = {"text": text, "cleaned": cleaned, "words": words, "method": method}
        if method == "svm":
            target, scores, probs = self.shap_svm(cleaned)
        else:
            probs = self.predict_proba([cleaned])[0]
            if method == "ig":
                target, scores, delta = self.integrated_gradients(cleaned)
                result["ig_convergence_delta"] = delta
            elif method == "shap":
                target, scores = self.shap_bert(cleaned)
            else:
                raise ValueError(method)
        result.update({
            "label": config.ID2LABEL[target], "label_id": int(target),
            "probs": {config.ID2LABEL[i]: float(p) for i, p in enumerate(probs)},
            "scores": [float(s) for s in scores],
            # Proposal Fig. 1: Ham ends the pipeline — suspicious phrases are
            # only produced for messages classified as Phish or Spam.
            "phrases": ([] if target == config.LABEL2ID["ham"]
                        else suspicious_phrases(words, scores, top_k=top_k)),
        })
        return result


def to_html(result):
    """Words coloured by score: red = pushes towards the predicted label."""
    scores = np.asarray(result["scores"])
    m = np.abs(scores).max() or 1.0
    spans = []
    for w, s in zip(result["words"], scores):
        a = min(abs(s) / m, 1.0)
        color = f"rgba(220,38,38,{a:.2f})" if s > 0 else f"rgba(37,99,235,{a * 0.6:.2f})"
        spans.append(f'<span title="{s:+.3f}" style="background:{color};padding:1px 2px;'
                     f'border-radius:3px">{w.replace("<", "&lt;").replace(">", "&gt;")}</span>')
    return " ".join(spans)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--method", choices=["ig", "shap", "svm"], default="ig")
    args = ap.parse_args()
    r = ScamExplainer().explain(args.text, method=args.method)
    print(f"\nPrediction: {r['label'].upper()}  " +
          "  ".join(f"{k}={v:.3f}" for k, v in r["probs"].items()))
    print(f"Method: {args.method}")
    order = np.argsort(r["scores"])[::-1]
    print("Top words pushing towards this label:")
    for i in order[:8]:
        if r["scores"][i] > 0:
            print(f"  {r['words'][i]:20s} {r['scores'][i]:+.4f}")
    print("Suspicious phrases:")
    for p in r["phrases"]:
        print(f"  \"{p['phrase']}\"  ({p['score']:.3f})")

"""
End-to-end ScamDetect analysis — the pipeline of proposal Fig. 1:

    message (text or screenshot via OCR)
      -> preprocessing
      -> three-class classification (fine-tuned DistilBERT, calibrated)
      -> Ham: stop, report legitimate
      -> Phish/Spam: tactic analysis -> suspicious phrases (IG / SHAP)
                     -> risk explanation -> safety advice

    from analyze import ScamDetect
    sd = ScamDetect()
    result = sd.analyze("Your account is suspended. Verify your PIN at bit.ly/x")

    python src/analyze.py "message text"          # prints a full report
    python src/analyze.py --image screenshot.png   # OCR first
"""
import os
import sys
import json
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from text_cleaning import clean_text
from explain import ScamExplainer
from tactics import TacticDetector
from risk import explain_risk, risk_score

TESSERACT_PATHS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                   r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                   "/usr/bin/tesseract", "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"]


import re

# phone-UI lines that are not part of the message itself
UI_LINE_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}\b"                                  # status-bar clock "11:40"
    r"|\b(LTE|5G|4G|3G|VoLTE|Wi-?Fi)\b"                     # network indicators
    r"|^\s*(Text Message|iMessage)\b"                       # thread header
    r"|^\s*(SMS|MMS|RCS)\s*$"
    r"|^\s*(Today|Yesterday|Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*\b.{0,25}\d{1,2}:\d{2}\s*(AM|PM)?\s*$"
    # delivery status only when it is the whole line ("Delivered", "Read 9:41 AM"),
    # so a message line such as "delivered due to an unpaid fee" is kept
    r"|^\s*(Delivered|Read|Seen|Sent)(\s+\d{1,2}:\d{2}\s*(AM|PM)?)?\s*$"
    r"|^\s*(Text Message|Type a message|Message)\s*$", re.IGNORECASE)
MIN_WORD_CONF = 45
# a "clean" token looks like a word, number, amount, code, link, phone or email
CLEAN_TOKEN_RE = re.compile(
    r"^[\"'“‘(\[]*("
    r"[A-Za-z][a-z]*(['’][a-z]+)?|[A-Z]{2,}[a-z]*|[A-Za-z]+[_-][A-Za-z]+"     # words, PayPal_Inc
    r"|[$€£₹]?\+?\d[\d,.:/-]*[A-Za-z]{0,3}|#?[A-Za-z0-9]{4,}"                # numbers, IDs
    r"|https?://\S*|\S+\.\S+|\S+@\S+"                                        # links (also split ones), emails
    r")[\"'”’)\].,:;!?-]*$")


def _good_token(tok):
    alnum = sum(ch.isalnum() for ch in tok)
    return alnum >= 1 and alnum / len(tok) >= 0.5


def clean_ocr_lines(lines):
    """Drops phone-UI lines and symbol junk from OCR output lines."""
    out = []
    for line in lines:
        line = re.sub(r"^[^\w$€£₹+#]+", "", line.strip())    # leading quotes, brackets, bullets
        if not line or UI_LINE_RE.search(line):
            continue
        toks = line.split()
        clean = [t for t in toks if CLEAN_TOKEN_RE.match(t)]
        # icon rows / keyboard rows / stray marks: mostly non-word tokens
        if len(clean) / len(toks) < 0.6 or sum(ch.isalpha() for t in clean for ch in t) < 2:
            continue
        # icon rows read as letters ("O Ga"): several tokens, all one or two characters
        if len(toks) >= 2 and max(len(t) for t in toks) <= 2:
            continue
        out.append(" ".join(t for t in toks if _good_token(t)))
    return out


def ocr_image(image):
    """Extracts the message text from a PIL image (screenshot of an SMS / email):
    OCR with per-word confidence, then phone-UI lines and icon junk are removed."""
    import shutil
    import pytesseract
    from PIL import ImageOps
    if not shutil.which("tesseract"):
        for p in TESSERACT_PATHS:
            if os.path.exists(p):
                pytesseract.pytesseract.tesseract_cmd = p
                break
    img = ImageOps.exif_transpose(image).convert("L")
    if img.width < 1000:                      # upscale small phone screenshots
        s = 1000 / img.width
        img = img.resize((int(img.width * s), int(img.height * s)))
    # dark-mode screenshots: make text dark on light
    import numpy as np
    if np.asarray(img).mean() < 110:
        img = ImageOps.invert(img)
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    lines = {}
    for i, word in enumerate(data["text"]):
        if not word.strip() or float(data["conf"][i]) < MIN_WORD_CONF:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    ordered = [" ".join(ws) for _, ws in sorted(lines.items())]
    return " ".join(clean_ocr_lines(ordered))


class ScamDetect:
    def __init__(self):
        self.explainer = ScamExplainer()
        self.tactics = TacticDetector()

    def analyze(self, text, method="ig"):
        cleaned = clean_text(text)
        if len(cleaned.split()) == 0:
            raise ValueError("Empty message")
        probs = self.explainer.predict_proba([cleaned])[0]
        probs = {config.ID2LABEL[i]: float(p) for i, p in enumerate(probs)}
        label = max(probs, key=probs.get)

        # Short-message rule (application layer, not the model): a message of
        # <= 3 words with no link, phone number, email, digits/money and no scam
        # tactic ("hi", "hello there", "good morning") contains nothing that could
        # be a scam, and the model cannot judge it from so little text.
        short_rule = False
        if (label != "ham" and len(cleaned.split()) <= 3
                and not re.search(r"<url>|<phone>|<email>|\d|[$€£₹]|\bnu\.?\b|\brs\.?\b", cleaned)
                and not self.tactics.detect(cleaned, already_clean=True)):
            short_rule = True
            label = "ham"

        result = {"text": text, "cleaned": cleaned, "label": label, "probs": probs,
                  "short_message_rule": short_rule,
                  "tactics": [], "phrases": [], "words": cleaned.split(), "scores": None}

        # explanation for every message (so a Ham verdict can also be inspected),
        # but tactics + suspicious phrases only for Phish/Spam (Fig. 1)
        ex = self.explainer.explain(cleaned, method=method, already_clean=True)
        result["words"], result["scores"] = ex["words"], ex["scores"]
        if label != "ham":
            result["phrases"] = ex["phrases"]
            result["tactics"] = self.tactics.detect(cleaned, already_clean=True)

        score, level = risk_score(probs, label, result["tactics"])
        if short_rule:
            score, level = min(score, 10), "Low"
        result.update({"risk_score": score, "risk_level": level, "method": method})
        result.update(explain_risk(label, probs if not short_rule else
                                   {**probs, "ham": max(probs["ham"], 0.5)},
                                   result["tactics"], result["phrases"]))
        if short_rule:
            result["explanation"].append(
                "This is a short greeting with no link, number, money or request in it, so "
                "there is nothing that could be a scam. (The language model alone was unsure: "
                + ", ".join(f"{k} {v:.0%}" for k, v in probs.items()) + ".)")
        elif len(cleaned.split()) <= 3:
            result["explanation"].append(
                "This message is very short, so there is little for the model to go on. "
                "Judge it by who sent it and what they ask next.")
        return result


def print_report(r):
    print(f"\nClassification : {r['label'].upper()}  "
          + "  ".join(f"{k}={v:.2f}" for k, v in r["probs"].items()))
    print(f"Risk           : {r['risk_level']} ({r['risk_score']}/100)")
    if r["tactics"]:
        print("Tactics        : " + "; ".join(f"{t['label']} ({', '.join(t['evidence'][:3])})"
                                             for t in r["tactics"]))
    if r["phrases"]:
        print("Phrases        : " + " | ".join(p["phrase"] for p in r["phrases"][:3]))
    print("\nWhy:")
    for l in r["explanation"]:
        print("  - " + l)
    print("\nWhat to do:")
    for a in r["advice"]:
        print("  - " + a)
    print(f"\n{r['disclaimer']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--image")
    ap.add_argument("--method", choices=["ig", "shap"], default="ig")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.image:
        from PIL import Image
        msg = ocr_image(Image.open(a.image))
        print(f"[OCR] {msg}")
    else:
        msg = a.text
    res = ScamDetect().analyze(msg, method=a.method)
    print(json.dumps(res, indent=2) if a.json else "", end="")
    if not a.json:
        print_report(res)

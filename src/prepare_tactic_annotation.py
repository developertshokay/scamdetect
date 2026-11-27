"""
Tactic-analysis annotation set (proposal Sec 5.2 / 7.3, timeline Weeks 9–10)
============================================================================

    python src/prepare_tactic_annotation.py

Samples Phish and Spam messages for MANUAL multi-label tactic annotation
and pre-fills each tactic column with a rule-based SUGGESTION (1/0) so the
annotators only have to confirm or correct, not start from blank.

    data/tactics/tactic_annotation.csv   <- open in Excel / Google Sheets

Tactics (proposal Sec 5.2): urgency, threat, fake_reward, impersonation,
suspicious_link, sensitive_info_request. A message can have several.

Sampling: 600 messages = 300 phish + 300 spam, taken from TRAIN + VAL only
(the test set stays untouched), half SMS-style short messages where
available, 8–120 words so each one can be read quickly.

The suggestions are keyword rules and WILL be wrong sometimes. They are only a
starting point. See data/tactics/ANNOTATION_GUIDE.md.
"""
import os
import re
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

TACTIC_DIR = os.path.join(config.ROOT_DIR, "data", "tactics")
OUT_CSV = os.path.join(TACTIC_DIR, "tactic_annotation.csv")
N_PER_CLASS = 300

TACTIC_RULES = {
    "urgency": r"\burgent|\bimmediate(ly)?\b|\bnow\b|\btoday only|\bwithin \d+ ?(hours?|hrs?|minutes?|mins?|days?)"
               r"|\bexpir(e|es|ed|ing)\b|\blast chance|\basap\b|\bhurry|\blimited (time|offer|seats)"
               r"|\bfinal (notice|reminder)|\bdeadline|\b24 ?(hours|hrs)\b|\bact fast",
    "threat": r"\bsuspend|\blocked\b|\block(ed)? out|\bdeactivat|\bterminat|\b(will be|has been) (closed|deleted|blocked|disabled)"
              r"|\blegal action|\barrest|\bpenalt|\bfine[sd]?\b|\blose (access|your)|\bunauthori[sz]ed|\bunusual (sign|activity|login)"
              r"|\bcompromised|\bfraud(ulent)? (activity|charge)",
    "fake_reward": r"\bwon\b|\bwinner|\bprize|\bcongratulations|\breward|\bfree\b|\bgift|\bcash\b|\bclaim\b"
                   r"|\bselected\b|\bbonus|\blottery|\bjackpot|\brefund|\bvoucher|\b\d+% off|\bdiscount",
    "impersonation": r"\bpaypal|\bapple\b|\bamazon|\bnetflix|\bmicrosoft|\boffice ?365|\boutlook|\bgoogle|\bfacebook"
                     r"|\birs\b|\bhmrc|\bdhl\b|\bfedex|\bups\b|\busps|\bbank\b|\bbank of|\bwells fargo|\bchase\b|\bcitibank"
                     r"|\bcustomer (service|care|support)|\b(security|support|it|help ?desk) (team|department)"
                     r"|\badministrator|\bgovernment|\bpolice|\btax (office|department)|\bdear (customer|user|member|client)",
    "suspicious_link": r"<url>|\bclick (here|below|the link|this link|on the link)|\bfollow (the|this) link"
                       r"|\blog ?on to\b|\bvisit\b|\bopen the attachment|\bdownload"
                       r"|\b[a-z0-9-]+\.(com|net|org|co|info|biz|ly|io|me|xyz|top|cc|uk|in)\b",
    "sensitive_info_request": r"\bpassword|\bpass ?code|\bpin\b|\botp\b|\bverify (your|account|identity)|\bconfirm (your|account|identity)"
                              r"|\b(account|bank|card|billing|payment|personal) (details|information|info)|\bcredit card|\bdebit card"
                              r"|\bcvv\b|\bssn\b|\bsocial security|\blog ?in\b|\bsign ?in\b|\bupdate (your )?(details|information|account|billing)"
                              r"|\bkyc\b|\bidentity\b|\bsend (your|us) (bank|details)",
}
TACTICS = list(TACTIC_RULES)
COMPILED = {t: re.compile(p, re.I) for t, p in TACTIC_RULES.items()}


def suggest(text):
    return {t: int(bool(rx.search(text))) for t, rx in COMPILED.items()}


def run():
    os.makedirs(TACTIC_DIR, exist_ok=True)
    if os.path.exists(OUT_CSV):
        print(f"[stop] {OUT_CSV} already exists — not overwriting annotations. "
              f"Delete it first if you really want a fresh sample.")
        return
    df = pd.concat([pd.read_csv(config.TRAIN_CSV), pd.read_csv(config.VAL_CSV)])
    df = df[df["label_str"].isin(["phish", "spam"])].dropna(subset=["text"])
    nwords = df["text"].str.split().str.len()
    df = df[nwords.between(8, 120)]

    parts = []
    for label, g in df.groupby("label_str"):
        sms = g[g["channel"] == "sms"]
        n_sms = min(len(sms), N_PER_CLASS // 2)
        rest = g[g["channel"] != "sms"]
        parts += [sms.sample(n_sms, random_state=config.RANDOM_SEED),
                  rest.sample(N_PER_CLASS - n_sms, random_state=config.RANDOM_SEED)]
    s = pd.concat(parts).sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

    out = pd.DataFrame({"id": range(1, len(s) + 1), "class": s["label_str"],
                        "channel": s["channel"], "source": s["source"], "text": s["text"]})
    sug = pd.DataFrame([suggest(t) for t in out["text"]])
    for t in TACTICS:
        out[t] = sug[t]
    out["annotator"] = ""
    out["checked"] = 0          # set to 1 once a human has confirmed/corrected this row
    out["notes"] = ""
    out.to_csv(OUT_CSV, index=False)

    print(f"[DONE] {len(out)} messages -> {OUT_CSV}")
    print(out.groupby("class")["channel"].value_counts().to_string())
    print("\nSuggested tactic frequency (before human checking):")
    print(out.groupby("class")[TACTICS].mean().round(2).T.to_string())


if __name__ == "__main__":
    run()

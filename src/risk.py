"""
Risk assessment, risk explanation and safety advice (proposal Sec 7.5 / 13 / 14,
timeline Weeks 11–12).

Risk score (0–100), deliberately simple and transparent so it can be explained
to a non-technical user and described in the report:

    base  = P(phish) + 0.5 * P(spam)            (calibrated DistilBERT probabilities;
                                                 phishing is the more dangerous class)
    bonus = sum of tactic weights for the tactics detected (Phish/Spam only)
            sensitive-info request .15, impersonation .10, threat .10,
            suspicious link .10, urgency .05, fake reward .05
    score = 100 * min(1, base + bonus)

    Low < 30 <= Medium < 60 <= High
    (Spam is capped at Medium unless it also shows threat, impersonation or a
    sensitive-information request.)

The score is a guide, not proof: the proposal's limitation (Sec 4.3) that
"explainability does not guarantee that a message is fraudulent" is shown to
the user with every result.
"""

TACTIC_WEIGHTS = {"sensitive_info_request": 0.15, "impersonation": 0.10, "threat": 0.10,
                  "suspicious_link": 0.10, "urgency": 0.05, "fake_reward": 0.05}

LEVELS = [(60, "High"), (30, "Medium"), (0, "Low")]

CLASS_SUMMARY = {
    "ham": "This looks like a normal, legitimate message.",
    "spam": "This looks like spam: an unwanted promotional or bulk message.",
    "phish": "This looks like phishing: a message trying to trick you into giving away "
             "information, money or access.",
}

TACTIC_WHY = {
    "urgency": "It pressures you to act quickly ({ev}). Scammers rush you so you don't stop to check.",
    "threat": "It threatens a bad outcome ({ev}) to frighten you into acting.",
    "fake_reward": "It promises a prize, money or a gift you didn't earn ({ev}). Real prizes don't "
                   "arrive out of nowhere.",
    "impersonation": "It pretends to come from a known organisation or authority ({ev}). Anyone can "
                     "copy a name or logo.",
    "suspicious_link": "It wants you to click, visit or download something ({ev}). Links in unexpected "
                       "messages can lead to fake login pages or malware.",
    "sensitive_info_request": "It asks for private information ({ev}). Banks and services never ask "
                              "for passwords, PINs or OTPs by message.",
}

TACTIC_ADVICE = {
    "urgency": "Slow down. A real organisation will give you time; the deadline is a pressure trick.",
    "threat": "Don't panic. Check your account by opening the official app or website yourself, "
              "not through this message.",
    "fake_reward": "Don't pay any fee or share details to 'claim' a prize. If you didn't enter, "
                   "you didn't win.",
    "impersonation": "Contact the organisation using a number or website you already trust "
                     "(e.g. the number on your card or their official site), never the contact "
                     "details in the message.",
    "suspicious_link": "Don't tap the link or open attachments. If you already did, don't enter "
                       "any information, and run a security scan.",
    "sensitive_info_request": "Never share passwords, PINs, OTPs, card numbers or ID details. "
                              "If you already shared them, contact your bank or provider "
                              "immediately and change your passwords.",
}

GENERAL_ADVICE = {
    "phish": ["Do not reply, click, or call any number in the message.",
              "Report it to the organisation being impersonated and to your mobile/email provider.",
              "Delete the message after reporting it."],
    "spam": ["You can safely ignore and delete this message.",
             "Don't reply (even 'STOP' to unknown numbers can confirm your number is active).",
             "Block the sender if it keeps happening."],
    "ham": ["No action needed. As always, be careful if a message later asks for money or "
            "personal details."],
}

DISCLAIMER = ("ScamDetect is an automated aid. It can be wrong, and an explanation does not "
              "prove a message is fraudulent. When in doubt, verify with the sender through an "
              "official channel.")


def risk_score(probs, label, tactics):
    base = probs.get("phish", 0) + 0.5 * probs.get("spam", 0)
    bonus = 0.0 if label == "ham" else sum(TACTIC_WEIGHTS.get(t["tactic"], 0) for t in tactics)
    score = round(100 * min(1.0, base + bonus))
    level = next(name for cut, name in LEVELS if score >= cut)
    # Plain spam (ads, promotions) is a nuisance, not a danger: cap it at Medium
    # unless it also uses a dangerous tactic.
    dangerous = {"threat", "impersonation", "sensitive_info_request"}
    if label == "spam" and level == "High" and not any(t["tactic"] in dangerous for t in tactics):
        level = "Medium"
    return score, level


def _quote(evidence, n=3):
    ev = [e for e in evidence if len(e) > 2][:n]
    return ", ".join(f"“{e}”" for e in ev) if ev else "see highlighted words"


def explain_risk(label, probs, tactics, phrases):
    """Plain-language explanation + safety advice for one analysed message."""
    conf = probs[label]
    lines = [f"{CLASS_SUMMARY[label][:-1]} (model confidence {conf:.0%})."]
    if label != "ham":
        for t in tactics:
            lines.append(TACTIC_WHY[t["tactic"]].format(ev=_quote(t["evidence"])))
        if phrases:
            lines.append("The words that most influenced the decision: "
                         + ", ".join(f"“{p['phrase']}”" for p in phrases[:3]) + ".")
        if not tactics:
            lines.append("No specific scam tactic was detected; the decision is based on the "
                         "overall wording of the message.")
    if conf < 0.6:
        lines.append("The model is not very sure about this one, so treat the result with caution.")

    advice = list(GENERAL_ADVICE[label])
    if label != "ham":
        advice = [TACTIC_ADVICE[t["tactic"]] for t in tactics] + advice
    return {"explanation": lines, "advice": list(dict.fromkeys(advice)), "disclaimer": DISCLAIMER}

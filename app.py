"""
ScamDetect — Streamlit web prototype (proposal Sec 7.5, Weeks 13–14)

    streamlit run app.py

Paste a message or upload a screenshot (OCR). The app shows:
  classification (Ham / Phish / Spam) with calibrated confidence,
  risk score and level, detected social-engineering tactics with evidence,
  suspicious phrases, the message with every word coloured by its influence
  (Integrated Gradients or SHAP), a plain-language risk explanation, and
  safety advice. Ham messages stop after classification (proposal Fig. 1).
"""
import os
import sys
import html

import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from analyze import ScamDetect, ocr_image  # noqa: E402
from explain import to_html  # noqa: E402

st.set_page_config(page_title="ScamDetect", page_icon="🛡️", layout="centered")

CLASS_STYLE = {
    "ham": ("✅ Legitimate (Ham)", "#15803d", "#dcfce7"),
    "spam": ("📢 Spam", "#b45309", "#fef3c7"),
    "phish": ("🎣 Phishing", "#b91c1c", "#fee2e2"),
}
RISK_COLOR = {"Low": "#15803d", "Medium": "#b45309", "High": "#b91c1c"}
# (title, expected type, message) — demo messages written for the app
SAMPLES = [
    ("Bank account suspended", "Phishing",
     "Dear customer, your bank account has been suspended due to unusual activity. "
     "Click here to verify your PIN immediately: http://bit.ly/secure-verify"),
    ("Prize claim (proposal example)", "Phishing / Spam",
     "Congratulations! You have won Nu. 50,000. Click the link below to claim your reward "
     "within 30 minutes."),
    ("Parcel delivery fee", "Phishing",
     "Your parcel is held at the depot due to an unpaid delivery fee of Nu. 85. Pay now to "
     "avoid return: https://track-parcel-help.com/pay"),
    ("Mobile KYC update", "Phishing",
     "URGENT: Your SIM will be blocked within 24 hours. Update your KYC details and share "
     "the OTP sent to you to keep your number active."),
    ("Work-from-home job", "Phishing",
     "You have been selected for a part-time online job earning Nu. 3,000 per day. Send your "
     "full name and bank account number on WhatsApp to start today."),
    ("Shop sale", "Spam",
     "MEGA SALE! Flat 50% off on all electronics this weekend only. Visit our store or shop "
     "online now. Reply STOP to opt out."),
    ("Ringtone subscription", "Spam",
     "Free ringtones! Text TONE to 85023 for this week's top hits. Msg and data rates may "
     "apply. Text STOP to unsubscribe."),
    ("Meeting reminder", "Legitimate",
     "Hi, just a reminder that our project meeting is moved to 3pm tomorrow in the lab. "
     "Please bring your laptop."),
    ("Message from family", "Legitimate",
     "Hey, are we still meeting for lunch tomorrow at 1? Let me know if you're running late."),
]

st.markdown("""
<style>
.verdict {border-radius:12px;padding:14px 18px;margin:6px 0 4px}
.verdict h2 {margin:0;font-size:1.5rem}
.chip {display:inline-block;border-radius:999px;padding:3px 10px;margin:2px 4px 2px 0;
       font-size:.85rem;border:1px solid #e5e7eb;background:#f9fafb;color:#111827}
.msg {line-height:2;font-family:ui-monospace,Menlo,monospace;font-size:.9rem;
      border:1px solid #e5e7eb;border-radius:8px;padding:10px 12px;background:#fff;color:#111827}
.small {color:#6b7280;font-size:.85rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models (first run only)…")
def load_models():
    from model_download import ensure_distilbert
    ensure_distilbert()          # downloads the model from Hugging Face if it is not on disk
    return ScamDetect()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    method = st.radio("Explanation method", ["ig", "shap"],
                      format_func=lambda m: {"ig": "Integrated Gradients (fast)",
                                             "shap": "SHAP (slower)"}[m])
    st.divider()
    st.subheader("About")
    st.markdown(
        "**Classifier:** fine-tuned DistilBERT. It gets 95.4% accuracy on the held-out "
        "test set. On 5,416 independent real messages from other sources it gets 78.5% "
        "right: it catches 97% of real phishing and leaves 90% of real email alone.\n\n"
        "**Tactics:** TF-IDF + logistic regression, plus rules, with cross-validated "
        "macro-F1 0.81.\n\n"
        "**Explanations:** Integrated Gradients and SHAP.")
    st.caption("CSA402 NLP · Tshokay Dorji & Yonten Choden · GCIT")

# ---------------------------------------------------------------- input
st.title("🛡️ ScamDetect")
st.write("Check a suspicious SMS or email. ScamDetect tells you whether it looks legitimate, "
         "spam or phishing, which scam tactics it uses, and what to do.")

if "msg" not in st.session_state:
    st.session_state.msg = ""


def clear_message():
    st.session_state.msg = ""


@st.cache_data(show_spinner=False, max_entries=20)
def ocr_bytes(data: bytes) -> str:
    import io
    return ocr_image(Image.open(io.BytesIO(data)))


tab_text, tab_samples, tab_img = st.tabs(["✍️ Paste message", "🧪 Sample scams",
                                         "🖼️ Screenshot"])
message = ""
with tab_text:
    message_text = st.text_area("Your message", key="msg", height=150,
                                placeholder="Copy the message from your SMS / email app and "
                                            "paste it here (Ctrl+V, or long-press → Paste)…")
    b1, b2 = st.columns([1, 1])
    go_text = b1.button("Analyse message", type="primary", key="go_text",
                        use_container_width=True)
    b2.button("Clear", key="clear", on_click=clear_message, use_container_width=True)
with tab_samples:
    st.write("Not sure what to try? Pick a sample message. These are examples written "
             "for this demo; they are not taken from the training data.")
    sample_clicked = None
    for i, (title, kind, text) in enumerate(SAMPLES):
        with st.container(border=True):
            c_txt, c_btn = st.columns([5, 1.3])
            c_txt.markdown(f"**{title}** · <span class='small'>{kind}</span>",
                           unsafe_allow_html=True)
            c_txt.caption(text)
            if c_btn.button("Analyse", key=f"sample_{i}", use_container_width=True):
                sample_clicked = text
with tab_img:
    st.write("**Copy** a screenshot (e.g. Win+Shift+S, or *Copy* on your phone) and "
             "paste it, or upload an image file.")
    try:
        from streamlit_paste_button import paste_image_button
        pasted = paste_image_button("📋 Paste screenshot from clipboard",
                                    key="paste_img", errors="raise").image_data
    except ImportError:
        pasted = None
        st.caption("Install `streamlit-paste-button` to enable pasting screenshots.")
    up = st.file_uploader("…or upload a screenshot (PNG/JPG)", type=["png", "jpg", "jpeg"])

    img_bytes = None
    if up is not None:
        img_bytes = up.getvalue()
    elif pasted is not None:
        import io
        buf = io.BytesIO()
        pasted.save(buf, format="PNG")
        img_bytes = buf.getvalue()

    ocr_text = ""
    if img_bytes is not None:
        import io
        st.image(Image.open(io.BytesIO(img_bytes)), width=320)
        with st.spinner("Reading text from the image…"):
            try:
                ocr_text = ocr_bytes(img_bytes)
            except Exception as e:      # tesseract missing, unreadable image...
                st.error(f"Could not read text from the image: {e}")
        ocr_text = st.text_area("Text found in the screenshot (you can correct it)",
                                value=ocr_text, height=110)
    go_img = st.button("Analyse screenshot", type="primary", key="go_img",
                       disabled=not ocr_text.strip())

if go_text:
    message = message_text
elif sample_clicked:
    message = sample_clicked
    st.markdown(f"**Analysing sample:** {html.escape(sample_clicked)}")
elif go_img:
    message = ocr_text

if (go_text or go_img) and not message.strip():
    st.warning("Please enter a message first.")
    st.stop()
if not message.strip():
    st.stop()

# ---------------------------------------------------------------- analysis
sd = load_models()
with st.spinner("Analysing…"):
    r = sd.analyze(message, method=method)

title, fg, bg = CLASS_STYLE[r["label"]]
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f'<div class="verdict" style="background:{bg};color:{fg}"><h2>{title}</h2>'
                f'<div>confidence {r["probs"][r["label"]]:.0%}</div></div>', unsafe_allow_html=True)
with c2:
    rc = RISK_COLOR[r["risk_level"]]
    st.markdown(f'<div class="verdict" style="border:2px solid {rc};color:{rc}">'
                f'<h2>{r["risk_level"]} risk</h2><div>score {r["risk_score"]}/100</div></div>',
                unsafe_allow_html=True)
    st.progress(r["risk_score"] / 100)

with st.expander("Class probabilities"):
    for k, name in [("ham", "Ham"), ("phish", "Phish"), ("spam", "Spam")]:
        st.write(f"{name}: {r['probs'][k]:.1%}")
        st.progress(r["probs"][k])

# tactics + phrases (Phish / Spam only)
if r["label"] != "ham":
    if r["tactics"]:
        st.subheader("Scam tactics detected")
        for t in r["tactics"]:
            ev = ", ".join(html.escape(e) for e in t["evidence"][:4])
            st.markdown(f'<span class="chip"><b>{t["label"]}</b></span> '
                        f'<span class="small">evidence: {ev}</span>', unsafe_allow_html=True)
    else:
        st.caption("No scam tactics (urgency, threats, fake rewards, impersonation, links, "
                   "requests for personal data) were found in this message.")
    if r["phrases"]:
        st.subheader("Suspicious phrases")
        st.markdown(" ".join(f'<span class="chip">“{html.escape(p["phrase"])}”</span>'
                             for p in r["phrases"][:5]), unsafe_allow_html=True)

st.subheader("Why")
for line in r["explanation"]:
    st.markdown(f"- {line}")

st.subheader("What you should do")
for a in r["advice"]:
    st.markdown(f"- {a}")

st.subheader("How the model read the message")
st.markdown(f'<div class="msg">{to_html(r)}</div>', unsafe_allow_html=True)
st.caption(f"Red words pushed the model towards **{r['label'].upper()}** and blue words pushed "
           f"away from it. Method: {'Integrated Gradients' if r['method'] == 'ig' else 'SHAP'}. "
           "The text is shown after cleaning: links, emails and phone numbers are replaced "
           "by tags.")

st.info(r["disclaimer"])

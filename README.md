# ScamDetect

Explainable scam detection for SMS and email messages. ScamDetect tells you whether a message
looks genuine (Ham), like Spam, or like Phishing, names the social engineering tactics it uses,
highlights the suspicious phrases (Integrated Gradients or SHAP), and gives a risk level with
plain-language safety advice. Messages can be pasted or uploaded as a phone screenshot (OCR).

Final project for CSA402 Natural Language Processing, Gyalpozhing College of Information
Technology, by Tshokay Dorji and Yonten Choden.

## Model

Fine-tuned DistilBERT: https://huggingface.co/TshokayDorji/scamdetect-distilbert
(95.4% accuracy on the held-out test set; 78.5% on 5,416 independent real messages).
The app downloads the model automatically on first start.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

Screenshot input also needs the Tesseract OCR program
(Windows: https://github.com/UB-Mannheim/tesseract/wiki, Linux: `apt install tesseract-ocr`).

ScamDetect is an automated aid and can be wrong. When in doubt, check with the sender
through an official channel.

"""
Central configuration for ScamDetect.
Every script imports paths/settings from here instead of hardcoding them,
so you only ever change one file.

The pipeline follows the Mid-Progress slides (docs/ScamDetect_MidProgress_Slides.pdf)
and the proposal (docs/Group10_CA1.pdf):
  merge sources -> clean -> dedupe -> label verification -> balance (downsample)
  -> 70/20/10 stratified split -> TF-IDF+SVM baseline -> DistilBERT
  -> untouched test set -> 20 hand-written real-world messages.
"""
import os

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(ROOT_DIR, "data", "raw")
EXTERNAL_DATA_DIR = os.path.join(RAW_DATA_DIR, "external")
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
UNSEEN_DIR = os.path.join(ROOT_DIR, "data", "unseen_holdout")

MODELS_DIR = os.path.join(ROOT_DIR, "models")
BASELINE_MODEL_DIR = os.path.join(MODELS_DIR, "baseline_svm")
DISTILBERT_MODEL_DIR = os.path.join(MODELS_DIR, "distilbert_scamdetect")
DISTILBERT_CKPT_DIR = os.path.join(MODELS_DIR, "distilbert_checkpoints")

RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
REPORTS_DIR = os.path.join(RESULTS_DIR, "reports")

LOGS_DIR = os.path.join(ROOT_DIR, "logs")

# ---------------------------------------------------------------------------
# DATA SOURCES (Step 0 — src/data_merge.py)
# ---------------------------------------------------------------------------
# Each source: path, text column, label column, raw-label -> class mapping,
# channel ("email" / "sms"), and priority (higher wins when the SAME cleaned
# text appears in several sources with conflicting labels).
SOURCES = {
    # Primary dataset from the proposal (Sec 5.1) — Kaggle
    # akshatsharma2/the-biggest-spam-ham-phish-email-dataset-300000
    "spam_ham_phish_300k": {
        "path": os.path.join(RAW_DATA_DIR, "df.csv"),
        "text_col": "text", "label_col": "label",
        "label_map": {"0": "ham", "1": "phish", "2": "spam"},
        "channel": "email", "priority": 1,
    },
    # Slides' "Phishing_Email_1.csv" — Kaggle subhajournal/phishingemails
    "phishing_email": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "phishingemails", "Phishing_Email.csv"),
        "text_col": "Email Text", "label_col": "Email Type",
        "label_map": {"safe email": "ham", "phishing email": "phish"},
        "channel": "email", "priority": 1,
    },
    # Nazario phishing corpus 2015–2025 (CC BY 4.0) — real, hand-collected
    # credential/account phishing. Added because the public "phish" labels in
    # the sources above are mostly spam (see README "Label verification").
    # Built by src/convert_nazario.py from the mbox files.
    "nazario_phishing": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "nazario-phishing", "nazario_2015_2025.csv"),
        "text_col": "text", "label_col": "label",
        "label_map": {"phish": "phish"},
        "channel": "email", "priority": 2,
    },
    # DailyDialog (Li et al., 2017; CC BY-NC-SA 4.0) — everyday conversational
    # messages as extra HAM. Added because short greetings ("hello", "hi") were
    # misclassified: Ham was mostly long business email. Built by
    # src/convert_dailydialog.py from the TRAIN/VALIDATION dialogues only.
    "dailydialog": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "dailydialog", "dailydialog_ham.csv"),
        "text_col": "text", "label_col": "label",
        "label_map": {"ham": "ham"},
        "channel": "chat", "priority": 2,
    },
    # Real legitimate transactional SMS (bank alerts, OTPs, data/recharge notices,
    # deliveries) from Kaggle dshah1612/sms-data (real Indian inboxes, unlabelled),
    # selected with strict rules by src/convert_transactional_sms.py. Added
    # because legitimate alerts were flagged on the independent real-SMS test.
    "transactional_sms": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "transactional_sms", "transactional_ham.csv"),
        "text_col": "text", "label_col": "label",
        "label_map": {"ham": "ham"},
        "channel": "sms", "priority": 2,
    },
    # Real SMS phishing imitating bank / SIM-KYC / utility / delivery messages, from
    # Kaggle gokhansoyturk/smishing-sms-dataset, strictly filtered (and checked
    # against the independent test set) by src/convert_smishing.py. Added because
    # after the transactional Ham, link-free bank-style scams were called Ham.
    "smishing": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "smishing", "smishing_phish.csv"),
        "text_col": "text", "label_col": "label",
        "label_map": {"phish": "phish"},
        "channel": "sms", "priority": 2,
    },
    # UCI SMS Spam Collection (Almeida et al. 2011 — proposal ref [3])
    # Kaggle uciml/sms-spam-collection-dataset
    "uci_sms_spam": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "sms-spam-collection-dataset", "spam.csv"),
        "text_col": "v2", "label_col": "v1", "encoding": "latin-1",
        "label_map": {"ham": "ham", "spam": "spam"},
        "channel": "sms", "priority": 2,
    },
    # SMS Phishing Dataset (Mishra & Soni, 2022, Mendeley Data f45bkkt8pr v1)
    # — the only public 3-class ham/spam/smishing SMS corpus. Its labels
    # override UCI's binary ones for overlapping messages.
    "mendeley_sms_phishing": {
        "path": os.path.join(EXTERNAL_DATA_DIR, "mendeley-sms-phishing", "Dataset_5971.csv"),
        "text_col": "TEXT", "label_col": "LABEL", "encoding": "latin-1",
        "label_map": {"ham": "ham", "spam": "spam", "smishing": "phish"},
        "channel": "sms", "priority": 3,
    },
}
# NOTE: the slides also list phishing_site_urls (Kaggle taruntiwarihp/phishing-site-urls).
# It contains bare URLs, not messages; with the project's own cleaning (URL ->
# <URL> placeholder) ~30% collapse to the single token "<url>" and the rest are
# URL fragments, so it is excluded from the message classifier (see README).

MERGED_RAW_CSV = os.path.join(PROCESSED_DATA_DIR, "merged_raw.csv")
CLEANED_CSV = os.path.join(PROCESSED_DATA_DIR, "cleaned_full.csv")
BALANCED_CSV = os.path.join(PROCESSED_DATA_DIR, "balanced.csv")
TRAIN_CSV = os.path.join(PROCESSED_DATA_DIR, "train.csv")
VAL_CSV = os.path.join(PROCESSED_DATA_DIR, "val.csv")
TEST_CSV = os.path.join(PROCESSED_DATA_DIR, "test.csv")
LABEL_ISSUES_CSV = os.path.join(PROCESSED_DATA_DIR, "label_issues_removed.csv")

# 20 hand-written messages from the slides' real-world test (never trained on)
REAL_WORLD_CSV = os.path.join(UNSEEN_DIR, "unseen_real_world.csv")
# 1,000 everyday chat messages from DailyDialog's TEST dialogues (never trained on)
EVERYDAY_CHAT_CSV = os.path.join(UNSEEN_DIR, "everyday_chat_test.csv")

# ---------------------------------------------------------------------------
# LABELS (proposal Section 5.1)
# ---------------------------------------------------------------------------
LABEL2ID = {"ham": 0, "phish": 1, "spam": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = 3

# ---------------------------------------------------------------------------
# PREPROCESSING / SPLITS (slides p.4–5)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

MIN_CHAR_LEN = 3          # drop messages shorter than this after cleaning
# Email rows with < 3 words are fragments whose content was lost when the corpus
# was built (e.g. image-only spam reduced to "here", "goodbye", a name). They
# taught the model "tiny message = spam", so "hi"/"hello" became Spam/Phish.
# Short SMS / chat messages are real and are kept.
MIN_EMAIL_WORDS = 3
MAX_CHAR_LEN = 5000       # drop absurdly long outliers (rare, corrupt rows)

# Label verification (proposal Sec 5.3)
DROP_CEAS_PHISH = True          # drop CEAS-2008 spam rows mislabelled as phish
CONFIDENT_LEARNING = True       # out-of-fold confident-learning label pruning
CL_FOLDS = 5
CL_PROTECTED_SOURCES = ["mendeley_sms_phishing",   # hand-labelled 3-class source
                        "nazario_phishing"]        # hand-collected phishing

# Balancing: every class is downsampled to the same count (slides p.4).
# Originally 16,700/class (50,100 rows; train 35k, inside the proposal's 20-40k
# laptop range). Raised to 22,000/class (66,000 rows; train 46k) because the
# cap forced Ham to drop real emails when chat/SMS Ham was added, which hurt
# the independent real-data test (results/reports/external_eval_*.json). The
# RTX 5070 handles this; proposal Sec 8 allows sizes "adjusted according to
# available laptop resources". The phish class has ~23k rows, so 22k is the max.
PER_CLASS_COUNT = 22000
# Ham gets more rows than Phish/Spam so that EMAIL Ham is not squeezed out by the
# SMS / chat / transactional Ham (v4 lost 10 points on real legitimate email when
# Ham was capped at 22k in total). The imbalance is corrected with class-weighted
# loss in train_distilbert.py (the SVM already uses class_weight='balanced').
HAM_COUNT = 32000
KEEP_ALL_SMS = True       # SMS rows are scarce — never downsample them away
KEEP_ALL_SOURCES = ["nazario_phishing", "dailydialog", "transactional_sms", "smishing"]   # scarce, high-quality: kept whole

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.20
TEST_FRACTION = 0.10

# ---------------------------------------------------------------------------
# BASELINE (TF-IDF + SVM) — tuned on the validation set (slides p.6)
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
SVM_C_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

# ---------------------------------------------------------------------------
# DISTILBERT (slides p.7)
# ---------------------------------------------------------------------------
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
MAX_SEQ_LENGTH = 256                 # RTX 5070 8GB handles 256 at bs 16
DISTILBERT_BATCH_SIZE = 16
DISTILBERT_EVAL_BATCH_SIZE = 64
DISTILBERT_EPOCHS = 16               # upper bound; early stopping picks best epoch
DISTILBERT_LR = 3e-5
DISTILBERT_WEIGHT_DECAY = 0.05
DISTILBERT_DROPOUT = 0.2
DISTILBERT_ATTENTION_DROPOUT = 0.2
DISTILBERT_WARMUP_RATIO = 0.06
DISTILBERT_LR_SCHEDULER = "linear"
EARLY_STOPPING_PATIENCE = 3          # epochs without val macro-F1 improvement


def ensure_dirs():
    for d in [RAW_DATA_DIR, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR, UNSEEN_DIR,
              MODELS_DIR, BASELINE_MODEL_DIR, DISTILBERT_MODEL_DIR, RESULTS_DIR,
              FIGURES_DIR, REPORTS_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)

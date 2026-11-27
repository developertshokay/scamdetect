"""
Downloads the fine-tuned DistilBERT model from the Hugging Face Hub when it is
not present locally (used by the deployed web app; GitHub cannot store the
257 MB model file).  Model: https://huggingface.co/TshokayDorji/scamdetect-distilbert
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

HF_MODEL_REPO = "TshokayDorji/scamdetect-distilbert"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "calibration.json"]


def ensure_distilbert():
    target = config.DISTILBERT_MODEL_DIR
    if all(os.path.exists(os.path.join(target, f)) for f in FILES):
        return target
    from huggingface_hub import snapshot_download
    os.makedirs(target, exist_ok=True)
    snapshot_download(repo_id=HF_MODEL_REPO, local_dir=target, allow_patterns=FILES)
    return target

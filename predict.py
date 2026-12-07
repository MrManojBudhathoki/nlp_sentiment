"""
FinBERT sentiment predictor — production path.

Outputs:
  - sentiment label (positive / negative / neutral)
  - confidence + full probability distribution
  - features: [CLS embedding (768) | P(neg), P(neu), P(pos)] ready for a downstream NN
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "models/finbert"
FALLBACK_MODEL = "ProsusAI/finbert"


@lru_cache(maxsize=1)
def _load():
    path = MODEL_DIR if os.path.isdir(MODEL_DIR) and os.path.exists(
        os.path.join(MODEL_DIR, "config.json")
    ) else FALLBACK_MODEL

    meta_path = os.path.join(MODEL_DIR, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(device)
    model.eval()

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    max_length = int(meta.get("max_length", 128))
    feature_dim = int(meta.get("feature_dim", model.config.hidden_size + len(id2label)))

    return {
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
        "id2label": id2label,
        "label2id": label2id,
        "max_length": max_length,
        "feature_dim": feature_dim,
        "hidden_size": model.config.hidden_size,
        "source": path,
    }


TRADING_LABEL = {"negative": "bearish", "neutral": "neutral", "positive": "bullish"}


def _ordered_prob_vector(probs: np.ndarray, id2label: dict) -> np.ndarray:
    """Always return probs in [negative, neutral, positive] order for stable NN input."""
    order = ["negative", "neutral", "positive"]
    out = []
    for name in order:
        # skip missing labels gracefully
        idxs = [i for i, v in id2label.items() if v == name]
        out.append(float(probs[idxs[0]]) if idxs else 0.0)
    return np.asarray(out, dtype=np.float64)


@torch.inference_mode()
def forward(text: str):
    bundle = _load()
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]

    enc = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=bundle["max_length"],
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    outputs = model(**enc, output_hidden_states=True)
    logits = outputs.logits[0]
    probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
    # CLS token from last hidden state
    cls = outputs.hidden_states[-1][0, 0, :].detach().cpu().numpy().astype(np.float64)

    pred_id = int(np.argmax(probs))
    sentiment = bundle["id2label"][pred_id]
    confidence = float(probs[pred_id])
    ordered = _ordered_prob_vector(probs, bundle["id2label"])

    features = np.concatenate([cls, ordered])

    return {
        "sentiment": sentiment,
        "trading_label": TRADING_LABEL[sentiment],
        "confidence": confidence,
        "probabilities": {
            "negative": float(ordered[0]),
            "neutral": float(ordered[1]),
            "positive": float(ordered[2]),
        },
        "raw_probability": float(ordered[2]),  # P(positive) — backwards compat
        "logit": float(logits[pred_id].detach().cpu()),
        "logits": logits.detach().cpu().numpy().astype(np.float64),
        "cls": cls,
        "features": features,
        "feature_dim": bundle["feature_dim"],
        "model_source": bundle["source"],
    }


def predict(text: str, verbose: bool = True):
    """Predict sentiment for one headline. Returns NN-ready features."""
    out = forward(text)
    if verbose:
        p = out["probabilities"]
        print(
            f"  [probs] neg={p['negative']:.3f}  "
            f"neu={p['neutral']:.3f}  pos={p['positive']:.3f}"
        )
    return {
        "sentiment": out["sentiment"],
        "trading_label": out["trading_label"],
        "confidence": round(out["confidence"], 4),
        "probability": round(out["confidence"], 4),
        "raw_probability": round(out["raw_probability"], 4),
        "probabilities": {k: round(v, 4) for k, v in out["probabilities"].items()},
        "cleaned_text": text.strip(),
        "features": out["features"],
        "feature_dim": out["feature_dim"],
        "cls": out["cls"],
        "model_source": out["model_source"],
    }


def predict_batch(texts: list[str]) -> np.ndarray:
    """Encode many headlines → (N, feature_dim) for a downstream NN."""
    return np.vstack([forward(t)["features"] for t in texts])


def polarity_score(text: str) -> float:
    """
    Scalar in [-1, 1] for pipelines that want a single continuous signal:
      +1 = fully positive, 0 = neutral, -1 = fully negative
    """
    p = forward(text)["probabilities"]
    return float(p["positive"] - p["negative"])


if __name__ == "__main__":
    bundle = _load()
    print("FinBERT sentiment predictor ready.")
    print(f"  model: {bundle['source']}")
    print(f"  device: {bundle['device']}")
    print(f"  labels: {bundle['label2id']}")
    print(f"  downstream feature dim: {bundle['feature_dim']}")
    print("Type a sentence (or 'quit' to exit).\n")

    while True:
        text = input("> ").strip()
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            continue
        result = predict(text)
        print(
            f"  {result['trading_label'].upper()}  "
            f"({result['confidence'] * 100:.1f}% confidence)"
        )
        p = result["probabilities"]
        print(
            f"  P(neg)={p['negative']:.3f}  "
            f"P(neu)={p['neutral']:.3f}  "
            f"P(pos)={p['positive']:.3f}"
        )
        print(f"  polarity={polarity_score(text):+.3f}")
        print(f"  features shape: {result['features'].shape}  (ready for next NN)\n")

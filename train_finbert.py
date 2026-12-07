"""
Fine-tune FinBERT (ProsusAI/finbert) on Financial PhraseBank.

Uses all 3 classes: negative / neutral / positive.
Saves model to models/finbert/ and a small meta JSON for the predictor.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "ProsusAI/finbert"
DATA_PATH = "data/financial_phrasebank.csv"
AUGMENTATION_PATH = "data/augmentation.csv"
OUT_DIR = "models/finbert"
MAX_LENGTH = 128
SEED = 42

# PhraseBank CSV: 0=negative, 1=neutral, 2=positive
# FinBERT id2label: 0=positive, 1=negative, 2=neutral
PHRASEBANK_TO_NAME = {0: "negative", 1: "neutral", 2: "positive"}


@dataclass
class EncodedDataset(Dataset):
    encodings: dict
    labels: list[int]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_frame():
    df = pd.read_csv(DATA_PATH)
    if os.path.exists(AUGMENTATION_PATH):
        aug = pd.read_csv(AUGMENTATION_PATH)
        print(f"Augmentation rows: {len(aug)}")
        df = pd.concat([df, aug], ignore_index=True)
    df = df.dropna(subset=["sentence", "label"]).copy()
    df["label_name"] = df["label"].map(PHRASEBANK_TO_NAME)
    df = df[df["label_name"].notna()].reset_index(drop=True)
    return df


def build_label_maps(model):
    """Align PhraseBank names to whatever id2label the checkpoint uses."""
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: int(k) for k, v in id2label.items()}
    # Normalize casing
    label2id = {k.lower(): v for k, v in label2id.items()}
    id2label = {v: k.lower() for k, v in label2id.items()}
    return id2label, label2id


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    df = load_frame()
    print(f"Samples: {len(df)}")
    print(df["label_name"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL)
    id2label, label2id = build_label_maps(model)
    model.config.id2label = id2label
    model.config.label2id = label2id
    print(f"Label map: {label2id}")

    df["y"] = df["label_name"].map(label2id)
    assert df["y"].notna().all(), "Label mapping failed"

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["y"]
    )
    train_df, val_df = train_test_split(
        train_df, test_size=0.15, random_state=SEED, stratify=train_df["y"]
    )
    print(f"Train={len(train_df)} Val={len(val_df)} Test={len(test_df)}")

    def encode(texts):
        return tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

    train_ds = EncodedDataset(encode(train_df["sentence"]), train_df["y"].tolist())
    val_ds = EncodedDataset(encode(val_df["sentence"]), val_df["y"].tolist())
    test_ds = EncodedDataset(encode(test_df["sentence"]), test_df["y"].tolist())

    # Class weights for imbalanced PhraseBank
    counts = train_df["y"].value_counts().sort_index()
    weights = len(train_df) / (len(counts) * counts.values.astype(np.float64))
    class_weights = torch.tensor(weights, dtype=torch.float32)
    print(f"Class weights: {dict(zip(counts.index.tolist(), weights.round(3)))}")

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=class_weights.to(logits.device)
            )
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

    steps_per_epoch = -(-len(train_df) // 16)  # ceil div, matches train batch size below
    warmup_steps = int(0.1 * steps_per_epoch * 4)  # 10% of total steps over 4 epochs

    args = TrainingArguments(
        output_dir=os.path.join(OUT_DIR, "runs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=4,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=20,
        save_total_limit=2,
        seed=SEED,
        report_to=[],
        fp16=False,
        dataloader_pin_memory=False,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    test_metrics = trainer.evaluate(test_ds)
    print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})

    # Detailed report
    pred_out = trainer.predict(test_ds)
    preds = np.argmax(pred_out.predictions, axis=-1)
    names = [id2label[i] for i in sorted(id2label)]
    print(classification_report(test_df["y"].tolist(), preds, target_names=names, digits=3))

    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    conf = np.max(
        torch.softmax(torch.tensor(pred_out.predictions), dim=-1).numpy(), axis=-1
    )
    meta = {
        "base_model": BASE_MODEL,
        "model_dir": OUT_DIR,
        "max_length": MAX_LENGTH,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "feature_dim": model.config.hidden_size + len(label2id),  # CLS + probs
        "hidden_size": model.config.hidden_size,
        "num_labels": len(label2id),
        "test_accuracy": float(test_metrics.get("eval_accuracy", 0)),
        "test_f1_macro": float(test_metrics.get("eval_f1_macro", 0)),
        "mean_test_confidence": float(conf.mean()),
        "median_test_confidence": float(np.median(conf)),
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved FinBERT to {OUT_DIR}/")
    print(f"Downstream feature dim: {meta['feature_dim']}")
    print(
        f"Test acc={meta['test_accuracy']:.3f}  "
        f"F1-macro={meta['test_f1_macro']:.3f}  "
        f"mean conf={meta['mean_test_confidence']:.3f}"
    )


if __name__ == "__main__":
    main()

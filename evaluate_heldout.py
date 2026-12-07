"""
Score the current models/finbert checkpoint against data/heldout_eval.csv —
sentences never seen during training, for an honest generalization check.

Run after every retrain:
    python evaluate_heldout.py
"""
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from predict import forward

LABEL_NAMES = ["bearish", "neutral", "bullish"]  # matches label ints 0, 1, 2


def main():
    df = pd.read_csv("data/heldout_eval.csv")
    preds = []
    for _, row in df.iterrows():
        out = forward(row["sentence"])
        p = out["probabilities"]
        pred_name = max(p, key=p.get)
        pred_label = {"negative": 0, "neutral": 1, "positive": 2}[pred_name]
        preds.append(pred_label)
        mark = "OK " if pred_label == row["label"] else "MISS"
        print(
            f"[{mark}] true={LABEL_NAMES[row['label']]:8s} "
            f"pred={LABEL_NAMES[pred_label]:8s} "
            f"conf={max(p.values()):.3f}  {row['sentence']}"
        )

    acc = (pd.Series(preds) == df["label"]).mean()
    print(f"\nHeld-out accuracy: {acc:.3f}  ({(pd.Series(preds) == df['label']).sum()}/{len(df)})")
    print(
        classification_report(
            df["label"], preds, target_names=LABEL_NAMES, digits=3, zero_division=0
        )
    )
    print("Confusion matrix (rows=true, cols=pred), order:", LABEL_NAMES)
    print(confusion_matrix(df["label"], preds))


if __name__ == "__main__":
    main()

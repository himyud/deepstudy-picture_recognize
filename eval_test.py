import csv
import json
from pathlib import Path

import numpy as np

from build_cache import load_one
from layers import SmallCNN
from normalize import load_norm_stats, normalize_batch
from scan import ROOT, scan_split

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
NUM_CLASSES = 7
SPLIT = "test" 
BATCH_SIZE = 32
USE_TTA = True

def load_model(model_path=None):
    if model_path is None:
        model_path = OUT_DIR / "best_model.npz"

    with open(CACHE_DIR / "class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)

    model = SmallCNN(num_classes=NUM_CLASSES, rng=np.random.default_rng(0))
    with np.load(model_path) as best:
        for name, param in model.parameters().items():
            param[...] = best[name]

    mean, std = load_norm_stats(CACHE_DIR)
    return model, class_names, mean, std

def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def predict(model, x, use_tta=False):
    logits = model.forward(x, training=False)
    if use_tta:
        x_flip = x[:, :, :, ::-1].copy()
        logits = (logits + model.forward(x_flip, training=False)) / 2.0
    return logits

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model, class_names, mean, std = load_model()
    label_map = {name: i for i, name in enumerate(class_names)}
    samples, _ = scan_split(ROOT / SPLIT, label_map)

    print(f"[{SPLIT}] {len(samples)} images, USE_TTA={USE_TTA}")

    y_true = []
    y_pred = []
    rows = []

    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        images = np.stack([load_one(path) for path, _ in batch])
        labels = np.array([label for _, label in batch], dtype=np.int64)

        x = normalize_batch(images, mean, std)
        probs = softmax(predict(model, x, use_tta=USE_TTA))

        pred = probs.argmax(axis=1)
        y_true.append(labels)
        y_pred.append(pred)

        for i, (path, true_label) in enumerate(batch):
            top3 = np.argsort(probs[i])[::-1][:3]
            top3_text = " | ".join(
                f"{class_names[j]} {probs[i, j]:.3f}" for j in top3
            )
            print(
                f"{path.name}: {class_names[pred[i]]} "
                f"({probs[i, pred[i]]:.3f}) | top3: {top3_text}"
            )
            rows.append([
                path.name,
                class_names[true_label],
                class_names[pred[i]],
                top3_text,
            ])

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    acc = (y_true == y_pred).mean()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    print(f"\n{SPLIT} accuracy: {acc:.4f}")
    print("confusion matrix:\n", cm)
    print("per-class recall:")
    for name, r in zip(class_names, recall):
        print(f"  {name:<28} {r:.3f}")

    suffix = "tta" if USE_TTA else "plain"
    np.savez(
        OUT_DIR / f"{SPLIT}_{suffix}_confusion.npz",
        cm=cm, recall=recall,
    )

    out_csv = OUT_DIR / f"{SPLIT}_{suffix}_predictions.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "predicted", "top3"])
        writer.writerows(rows)

    print("saved:", out_csv)


if __name__ == "__main__":
    main()

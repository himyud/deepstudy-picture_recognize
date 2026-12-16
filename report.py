import json
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def main():
    with np.load(OUT_DIR / "history.npz") as h:
        history = {key: h[key].tolist() for key in h.files}

    with np.load(OUT_DIR / "val_confusion.npz") as d:
        cm = d["cm"].astype(int)
        recall = d["recall"].astype(float)

    with open(CACHE_DIR / "class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)

    val_acc = np.array(history["val_acc"])
    best_epoch = int(np.argmax(val_acc)) + 1
    best_val_acc = float(val_acc.max())

    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    accuracy = float(np.diag(cm).sum() / cm.sum())

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }

    results = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "accuracy_from_confusion": accuracy,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "history": history,
    }

    out = OUT_DIR / "results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("best epoch:", best_epoch)
    print("best val accuracy: {:.4f}".format(best_val_acc))
    print("accuracy from confusion: {:.4f}".format(accuracy))
    print("confusion matrix:\n", cm)
    print("per-class:")
    for name in class_names:
        m = per_class[name]
        print(f"  {name:<28} {m['recall']:.3f}")
        #print(f"  {name:<28} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}“)
        #P是精确率， F1是P和R的调和平均
    print("saved:", out)


if __name__ == "__main__":
    main()
"""鲁棒性测试：在验证集上施加噪声、模糊、亮度和灰度扰动，
记录准确率变化，并统计各层激活的相对变化。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from build_cache import load_one
from eval_test import USE_TTA, load_model, predict, softmax
from normalize import normalize_batch
from scan import ROOT, scan_split

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
BATCH_SIZE = 32             # 评估时的批大小
MAX_LAYER_SAMPLES = 64      # 做层敏感性分析时取前多少张 val 图


def load_val():
    """加载最佳模型、类别名和全部 val 图片/标签。"""
    model, class_names, mean, std = load_model()
    label_map = {name: i for i, name in enumerate(class_names)}
    samples, _ = scan_split(ROOT / "val", label_map)

    images = [load_one(path) for path, _ in samples]
    labels = [label for _, label in samples]

    X = np.stack(images)                            # (N,192,144,3) uint8
    y = np.asarray(labels, dtype=np.int64)
    return model, class_names, mean, std, X, y


def add_noise(images, sigma, rng):
    """加高斯噪声，sigma 是像素值单位（0~255）。"""
    noise = rng.normal(0.0, sigma, size=images.shape).astype(np.float32)
    out = images.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def change_brightness(images, factor):
    """整体乘亮度系数，factor<1 变暗，>1 变亮。"""
    out = images.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def to_grayscale(images):
    """按标准亮度公式转灰度，再复制成三通道保持模型输入格式。"""
    rgb = images.astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def gaussian_blur(images, radius):
    """对每张图做 PIL 高斯模糊，radius 越大越模糊。"""
    out = np.empty_like(images)
    for i in range(images.shape[0]):
        pil = Image.fromarray(images[i])
        pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))
        out[i] = np.asarray(pil, dtype=np.uint8)
    return out


def evaluate_arrays(model, X, y, mean, std, use_tta=USE_TTA):
    """在给定图片数组上评估，返回总准确率和逐样本预测。"""
    preds = []
    for start in range(0, len(y), BATCH_SIZE):
        x = normalize_batch(X[start:start + BATCH_SIZE], mean, std)
        probs = softmax(predict(model, x, use_tta=use_tta))
        preds.append(probs.argmax(axis=1))

    preds = np.concatenate(preds)
    acc = float((preds == y).mean())
    return acc, preds


def forward_with_activations(model, x):
    """手动走一遍前向，返回若干关键层的输出，用于比较扰动前后的激活变化。"""
    acts = {}

    # 第一、二、三个卷积块
    x = model.conv1.forward(x); acts["conv1"] = x   # 卷积后、ReLU 前
    x = model.relu1.forward(x)
    x = model.pool1.forward(x)

    x = model.conv2.forward(x); acts["conv2"] = x
    x = model.relu2.forward(x)
    x = model.pool2.forward(x)

    x = model.conv3.forward(x); acts["conv3"] = x
    x = model.relu3.forward(x)
    x = model.pool3.forward(x)

    # GAP 和 GMP 两条池化分支
    avg = model.gap.forward(x)
    mx = model.gmp.forward(x)
    acts["gap"] = avg
    acts["gmp"] = mx

    # 拼接后接分类头
    x = np.concatenate([avg, mx], axis=1)
    x = model.fc1.forward(x); acts["fc1"] = x
    x = model.relu4.forward(x)
    x = model.dropout.forward(x, training=False)    # 评估时要关闭 Dropout
    x = model.fc2.forward(x); acts["logits"] = x

    return acts


def main():
    model, class_names, mean, std, X, y = load_val()

    print("val images:", X.shape)
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    # 8 个测试条件：干净基线 + 2 档噪声 + 2 档模糊 + 2 档亮度 + 灰度
    rng = np.random.default_rng(0)
    conditions = [
        ("clean", lambda x: x),
        ("noise sigma=10", lambda x: add_noise(x, 10, rng)),
        ("noise sigma=25", lambda x: add_noise(x, 25, rng)),
        ("blur r=1", lambda x: gaussian_blur(x, 1)),
        ("blur r=3", lambda x: gaussian_blur(x, 3)),
        ("brightness 0.5", lambda x: change_brightness(x, 0.5)),
        ("brightness 1.5", lambda x: change_brightness(x, 1.5)),
        ("grayscale", to_grayscale),
    ]

    # 用前 64 张 val 图计算干净状态下的各层激活作为基准
    subset = slice(0, min(MAX_LAYER_SAMPLES, len(y)))
    clean_x = normalize_batch(X[subset], mean, std)
    clean_acts = forward_with_activations(model, clean_x)

    results = []
    baseline = None

    print(f"\n{'condition':<20} {'accuracy':>9} {'delta':>8}")
    for name, fn in conditions:
        Xp = fn(X)                                  # 施加扰动
        acc, preds = evaluate_arrays(model, Xp, y, mean, std)

        if baseline is None:                        # 第一个 clean 作为基线
            baseline = acc

        # 逐类召回率
        recall = []
        for c in range(len(class_names)):
            mask = (y == c)
            recall.append(float((preds[mask] == c).mean()) if mask.any() else 0.0)

        # 扰动后的各层激活，与干净激活比较相对变化
        pert_x = normalize_batch(Xp[subset], mean, std)
        pert_acts = forward_with_activations(model, pert_x)

        sens = {}
        for layer in clean_acts:
            clean_mean = np.mean(np.abs(clean_acts[layer])) + 1e-8
            sens[layer] = float(
                np.mean(np.abs(pert_acts[layer] - clean_acts[layer])) / clean_mean
            )

        worst_layer = max(sens, key=sens.get)       # 相对变化最大的层

        results.append({
            "name": name,
            "accuracy": acc,
            "delta": acc - baseline,
            "per_class_recall": recall,
            "layer_sensitivity": sens,
            "most_sensitive_layer": worst_layer,
        })

        print(f"{name:<20} {acc:9.4f} {acc - baseline:+8.4f}  worst={worst_layer}")

    # 保存完整结果
    out = OUT_DIR / "robustness.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(
            {"conditions": results, "class_names": class_names},
            f, ensure_ascii=False, indent=2,
        )

    # 打印逐类召回表
    print("\nper-class recall:")
    print("condition".ljust(20) + "".join(f"{i:>7}" for i in range(len(class_names))))
    for r in results:
        print(
            r["name"].ljust(20)
            + "".join(f"{v:7.3f}" for v in r["per_class_recall"])
        )

    # 打印各层相对变化表
    print("\nlayer sensitivity (relative change):")
    layers = list(results[0]["layer_sensitivity"].keys())
    print("condition".ljust(20) + "".join(f"{l:>9}" for l in layers))
    for r in results:
        print(
            r["name"].ljust(20)
            + "".join(f"{r['layer_sensitivity'][l]:9.3f}" for l in layers)
        )

    print("saved:", out)


if __name__ == "__main__":
    main()

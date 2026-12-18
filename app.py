from pathlib import Path

import gradio as gr
import numpy as np

from build_cache import load_one
from eval_test import USE_TTA, load_model, predict, softmax
from normalize import normalize_batch

CACHE_DIR = Path(__file__).resolve().parent / "cache"

model, class_names, mean, std = load_model()

def classify(image_path):
    if image_path is None:
        return {}

    image = load_one(image_path)          # (192, 144, 3) uint8
    x = normalize_batch(image[None, ...], mean, std)

    logits = predict(model, x, use_tta=USE_TTA)
    probs = softmax(logits)[0]

    top3 = np.argsort(probs)[::-1][:3]
    return {class_names[i]: float(probs[i]) for i in top3}

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="filepath", label="上传茶叶图片"),
    outputs=gr.Label(num_top_classes=3, label="Top-3 类别与置信度"),
    title="茶叶病害识别",
    description="上传一张茶叶图片，模型会输出最可能的 3 个类别及置信度。",
)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps

from scan import ROOT, scan_split

CACHE_W, CACHE_H = 144, 192
OUT_DIR = Path(__file__).resolve().parent / "cache"
FILL = (255, 255, 255)

def build_label_map():
    train_dir = ROOT / "train"
    class_names = sorted(
        p.name for p in train_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    return class_names, {name: i for i, name in enumerate(class_names)}

def load_one(path, tw = CACHE_W, th = CACHE_H):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")  #前者按EXIF把图摆正，后者统一3通道
        w, h = im.size

        #图片横转90° && 宽高互换
        if w > h:     #宽度大于高度，就是横图了
            im = im.transpose(Image.ROTATE_90)  #逆时针90°
            w, h = im.size

        #等比缩放
        scale = min(tw / w, th / h)   #ooo,取最小值
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))  #round取整, max防止极端小图
        im = im.resize((nw, nh), Image.LANCZOS)

        #居中贴到白底画布上
        canvas = Image.new("RGB", (tw, th), FILL)
        canvas.paste(im, ((tw - nw) // 2, (th - nh)// 2))  #整除保证整数,把缩放图塞到画布正中
        arr = np.array(canvas, dtype = np.uint8)  #转换成3通道矩阵

    return arr

def main():
    class_names, label_map = build_label_map()
    OUT_DIR.mkdir(parents = True, exist_ok = True)

    for split in ["train", "val", "test"]:
        samples, _ = scan_split(ROOT / split, label_map)
        n = len(samples)

        x = np.empty((n, CACHE_H, CACHE_W, 3), dtype = np.uint8)
        y = np.empty((n, ), dtype = np.int64)

        for i, (path, label) in enumerate(samples):
            x[i] = load_one(path)
            y[i] = label
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"  {split}: {i + 1}/{n}")

        np.save(OUT_DIR / f"X_{split}.npy", x)
        np.save(OUT_DIR / f"y_{split}.npy", y)
        print(f"[{split}] X={x.shape}  y={y.shape}")

    #归一化计算：分块计算避免把整个训练集转换成float32
    x_train= np.load(OUT_DIR / "X_train.npy")    #把训练集读进内存
    n = x_train.shape[0]
    total = np.zeros(3, dtype = np.float64)   #累加像素值总和
    total_sq = np.zeros(3, dtype = np.float64)  #累加像素值平方和
    count = 0    #累加像素个数

    for start in range(0, n, 256):
        batch = x_train[start:start + 256].astype(np.float32) / 255.0  #取一批进行归一化，整数转浮点数
        total += batch.sum(axis = (0, 1, 2), dtype = np.float64)  #对前三个轴求和
        total_sq += (batch ** 2).sum(axis=(0, 1, 2), dtype = np.float64)  #逐元素平方求和
        count += batch.shape[0] * batch.shape[1] * batch.shape[2]  #累计像素个数，通道单独算

    mean = total /count                     #每个通道的值
    var = total_sq / count - mean ** 2      #计算方差
    std = np.sqrt(np.maximum(var, 1e-12))   #maximum兜底防止因浮点误差而出现负数

    np.savez(OUT_DIR / "norm_stats.npz",
             mean=mean.astype(np.float32),
             std=std.astype(np.float32))  #存数据，无需多言
    print("mean:", mean)
    print("std: ", std)

    with open(OUT_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)  #存储类别名单

    #每类取一张，横向拼接成预览图
    y_train= np.load(OUT_DIR / "y_train.npy")
    idx = [int(np.where(y_train == c)[0][0]) for c in range(len(class_names))]  #找出c类的第一个下标，c类是0到6的类别id
    preview = np.concatenate([x_train[i] for i in idx], axis=1)  #沿宽度方向拼图
    Image.fromarray(preview).save(OUT_DIR / "preview_train.png")  #存成png
    print("预览图:", OUT_DIR / "preview_train.png")

if __name__ == "__main__" :
    main()






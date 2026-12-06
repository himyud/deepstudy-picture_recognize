from pathlib import Path
import csv
from collections import Counter

import numpy as np
from PIL import Image, ImageFile

from scan import ROOT, scan_split

# 不要让 PIL 悄悄接受被截断的 JPEG
ImageFile.LOAD_TRUNCATED_IMAGES = False


def build_label_map():
    train_dir = ROOT / "train"
    class_names = sorted(
        p.name for p in train_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    return class_names, {name: i for i, name in enumerate(class_names)}


def check_one(path):
    info = {
        "ok": 0,
        "width": 0,
        "height": 0,
        "disp_width": 0,
        "disp_height": 0,
        "mode": "",
        "orientation": 0,
        "error": "",
    }
    try:
        with Image.open(path) as im:
            info["mode"] = im.mode
            info["width"], info["height"] = im.size
            info["orientation"] = int(im.getexif().get(0x0112, 1) or 1)
            im.load()  # 强制解码，截断/损坏会在这里抛异常

        if info["orientation"] in (5, 6, 7, 8):
            info["disp_width"], info["disp_height"] = info["height"], info["width"]
        else:
            info["disp_width"], info["disp_height"] = info["width"], info["height"]

        info["ok"] = 1
    except Exception as e:
        info["error"] = repr(e)
    return info


def main():
    class_names, label_map = build_label_map()
    rows = []

    for split in ["train", "val", "test"]:
        samples, _ = scan_split(ROOT / split, label_map)
        bad = 0
        for path, label in samples:
            info = check_one(path)
            if not info["ok"]:
                bad += 1
                print(f"[坏图] {path}")
                print(f"       {info['error']}")
            rows.append({
                "split": split,
                "label": label,
                "class": class_names[label],
                "path": str(path),
                **info,
            })
        print(f"[{split}] 检查 {len(samples)} 张，坏图 {bad} 张")

    out = Path(__file__).resolve().parent / "image_report.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("报告已写入:", out)

    # ---------------- 统计 ----------------
    ok_rows = [r for r in rows if r["ok"]]
    print(f"\n总计 {len(rows)} 张，可读 {len(ok_rows)} 张，坏图 {len(rows) - len(ok_rows)} 张")

    print("颜色模式:", Counter(r["mode"] for r in ok_rows))
    print("EXIF Orientation:", Counter(r["orientation"] for r in ok_rows))

    dw = np.array([r["disp_width"] for r in ok_rows])
    dh = np.array([r["disp_height"] for r in ok_rows])
    ratio = dw / dh
    short = np.minimum(dw, dh)

    print(f"显示宽度: min={dw.min()}  median={np.median(dw):.0f}  max={dw.max()}")
    print(f"显示高度: min={dh.min()}  median={np.median(dh):.0f}  max={dh.max()}")
    print(f"短边:     min={short.min()}  median={np.median(short):.0f}  max={short.max()}")
    print(f"宽高比:   min={ratio.min():.3f}  median={np.median(ratio):.3f}  max={ratio.max():.3f}")

    for split in ["train", "val", "test"]:
        sub = [r for r in ok_rows if r["split"] == split]
        r = np.array([x["disp_width"] / x["disp_height"] for x in sub])
        near = np.abs(r - 0.75) < 0.01
        s = np.array([min(x["disp_width"], x["disp_height"]) for x in sub])
        print(f"[{split}] {len(sub)} 张：3:4 占 {near.mean():.1%}，"
              f"需要补边 {len(sub) - near.sum()} 张，短边<300 的有 {(s < 300).sum()} 张")

    print("\n最小的 10 张：")
    for r in sorted(ok_rows, key=lambda x: min(x["disp_width"], x["disp_height"]))[:10]:
        print(f"  {r['disp_width']}x{r['disp_height']}  {r['path']}")

    print("\n宽高比最偏的 10 张：")
    for r in sorted(ok_rows,
                    key=lambda x: abs(x["disp_width"] / x["disp_height"] - 0.75),
                    reverse=True)[:10]:
        print(f"  {r['disp_width']}x{r['disp_height']}  {r['path']}")


if __name__ == "__main__":
    main()
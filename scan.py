from pathlib import Path
from collections import Counter    #计数字典

ROOT = Path(__file__).resolve().parent / 'data' / 'tea leaves' / 'chaye'

# 只认这些后缀；.JPG 会在后面统一转小写
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def scan_split(split_dir, label_map):
    """扫描一个 split，返回 (样本列表, 被跳过的条目列表)。"""
    samples = []   # 每个元素是 (图片路径, 标签id)
    skipped = []   # 不是图片、或不属于已知类别的条目

    if not split_dir.exists():
        print(f"[警告] 目录不存在：{split_dir}")
        return samples, skipped

    # sorted 保证每次运行顺序一致
    for class_dir in sorted(split_dir.iterdir()):
        # split 根目录下如果有散落文件，记录但不当作样本
        if class_dir.is_file():
            skipped.append(class_dir)
            continue
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name

        # val/test 出现 train 没有的类别时跳过，避免标签错位
        if class_name not in label_map:
            print(f"[警告] 未知类别，整个目录跳过：{class_dir}")
            skipped.extend(sorted(class_dir.iterdir()))
            continue

        label = label_map[class_name]

        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                samples.append((img_path, label))
            else:
                skipped.append(img_path)

    return samples, skipped


if __name__ == "__main__":
    train_dir = ROOT / "train"
    if not train_dir.exists():
        raise SystemExit(f"找不到训练集目录：{train_dir}")

    # 类别名单只从 train 生成，顺序固定
    class_names = sorted(
        p.name for p in train_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    label_map = {name: i for i, name in enumerate(class_names)}

    print("类别映射（固定，不要改顺序）：")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    all_samples = {}
    for split in ["train", "val", "test"]:
        samples, skipped = scan_split(ROOT / split, label_map)
        all_samples[split] = samples

        print(f"\n[{split}] 图片 {len(samples)} 张，跳过 {len(skipped)} 个条目")
        counts = Counter(label for _, label in samples)
        for i, name in enumerate(class_names):
            print(f"  {i:>2}  {name:<28} {counts.get(i, 0):>4} 张")

        if skipped:
            print("  跳过示例（前 5 个）：")
            for p in skipped[:5]:
                print("   ", p)

    # 取一条看看，确认路径和标签对得上
    print("\n第一条训练样本：", all_samples["train"][0])


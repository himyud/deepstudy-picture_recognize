# 2026 深度学习绘蓝杯 B 组 —— 茶叶病害识别

## 1. 任务与数据

本作品选择茶叶子集完成 7 类多类别分类：

1. Tea algal leaf spot
2. Brown Blight
3. Gray Blight
4. Helopeltis
5. Red spider
6. Green mirid bug
7. Healthy leaf

数据位于 `data/tea leaves/chaye/{train,val,test}/<类别>/`，预处理后的样本数为 train 3692、val 791、test 793。模型完全使用 NumPy 手写实现卷积、池化、反向传播和优化器，没有使用 PyTorch、TensorFlow、Paddle、MindSpore，也没有调用 NumPy/SciPy 现成的卷积或池化函数。

## 2. 目录结构

```text
scan.py               扫描数据集，建立类别 -> 标签映射
check_images.py       数据完整性、尺寸、EXIF 检查，生成 image_report.csv
build_cache.py        统一预处理并缓存为 144×192 的 uint8 .npy
dataset.py            TeaDataset 与 iterate_batches
normalize.py          按训练集 mean/std 标准化，NHWC -> NCHW
augment.py            水平翻转、亮度扰动等数据增强
layers.py             im2col、Conv2D、ReLU、MaxPool2D、GAP、GMP、Linear、SoftmaxCrossEntropy、SmallCNN
optim.py              SGD（momentum、weight_decay、学习率衰减）
train.py              训练、验证、保存最佳模型、画曲线、混淆矩阵
evaluate.py           官方独立评测脚本，读取 competition/dataset/test
eval_test.py          开发阶段的 val/test 评测脚本
app.py                Gradio 演示程序，上传图片显示 Top-3 置信度
robustness.py         噪声/模糊/亮度/灰度鲁棒性测试及逐层敏感性分析
report.py             由 history 和 confusion 生成 results.json
outputs/              训练产出的模型与结果（见下）
cache/                评测/演示需要的类别名和归一化统计量（完整 .npy 不随包提交）
```

## 3. 数据预处理

- `check_images.py` 检查全部图片可读、RGB、无坏图；所有图片宽度为 1200，横图（4:3）旋转 90° 变成竖图。
- `build_cache.py` 用 PIL 打开图片，`ImageOps.exif_transpose` 摆正，转 RGB，横图旋转 90°，等比缩放到 144×192，居中白底补边，保存为 uint8 的 `X_{split}.npy` 与 `y_{split}.npy`。
- `normalize.py` 只用训练集计算每通道均值和标准差（`cache/norm_stats.npz`），并把 `(B,192,144,3)` 转为 `(B,3,192,144)` 的 float32 数组。

## 4. 网络结构

```text
输入 (N,3,192,144)
Conv1 3→8, 3×3, pad=1 → ReLU → MaxPool2×2
Conv2 8→16, 3×3, pad=1 → ReLU → MaxPool2×2
Conv3 16→64, 3×3, pad=1 → ReLU → MaxPool2×2
GlobalAvgPool (64) 与 GlobalMaxPool (64) 拼接 → 128 维
Linear 128→64 → ReLU → Dropout(0.2)
Linear 64→7 → logits
```

卷积通过自写 `im2col + np.matmul` 实现；GAP/GMP、池化、ReLU、Dropout 的前向和反向均为手写 NumPy。

## 5. 训练设置与结果

- 优化器：SGD，`lr=0.003`，`momentum=0.9`，`weight_decay=1e-4`；第 10、20 轮学习率各乘 0.5，之后保持 0.00075。
- 批大小 16，训练 45 轮；训练集增强仅使用水平翻转和 ±10% 亮度扰动，不使用几何平移/旋转增强（实验表明会降低验证准确率）。
- 最佳模型根据验证集准确率保存：`outputs/best_model.npz`。
- 验证集最佳准确率：**0.8344**（clean train acc 0.8936）。
- 最终测试集准确率：**0.8310**（使用水平翻转 TTA，测试集仅推理一次）。

验证集混淆矩阵与逐类召回见 `outputs/results.json`、`outputs/val_confusion.npz`；训练 loss/accuracy 曲线见 `outputs/curves.png`。

测试集逐张预测与结果见 `outputs/test_tta_predictions.csv`、`outputs/test_result.txt`。

## 6. 鲁棒性测试

在验证集（791 张）上施加扰动，clean 准确率 0.8344：

| 条件 | accuracy | delta |
|---|---:|---:|
| noise sigma=10 | 0.6915 | -0.1429 |
| noise sigma=25 | 0.3047 | -0.5297 |
| blur r=1 | 0.6258 | -0.2086 |
| blur r=3 | 0.4046 | -0.4298 |
| brightness 0.5 | 0.6233 | -0.2111 |
| brightness 1.5 | 0.7535 | -0.0809 |
| grayscale | 0.2326 | -0.6018 |

各层激活相对变化显示：噪声/亮度扰动在 conv1、conv2 层变化最大；模糊扰动在 logits 层相对变化最大（误差累积到输出）；灰度扰动在 conv1 和 logits 都显著变化，说明颜色相关低层滤波器对灰度最敏感。完整结果见 `outputs/robustness.json`。

## 7. 运行方式

建议使用 Conda 环境：

```powershell
conda activate cup
python build_cache.py      # 从原始图片生成 cache（需要 data/tea leaves/chaye）
python train.py            # 重新训练，输出 outputs/
python evaluate.py         # 官方评测：读取 competition/dataset/test，输出 accuracy 与混淆矩阵
python app.py              # 启动 Gradio 演示，上传图片输出 Top-3 置信度
python robustness.py       # 验证集鲁棒性测试
```

`evaluate.py` 使用相对路径 `competition/dataset/test`，会从脚本同级目录读取 `best_model.npz`、`class_names.json`、`norm_stats.npz`，逐张打印预测类别并计算准确率和混淆矩阵。因为最终 test 只允许推理一次，开发阶段请使用验证集或 `eval_test.py`；提交的官方评测脚本为 `evaluate.py`。

`app.py` 的演示界面会加载 `outputs/best_model.npz`、`cache/class_names.json` 和 `cache/norm_stats.npz`，请保持这些文件在脚本同级对应目录。

> 说明：完整 `cache/X_*.npy` 体积较大，不随交付包提交；评测和演示只需要 `cache/class_names.json` 与 `cache/norm_stats.npz`。如果需要重新训练，请先运行 `build_cache.py` 从原始数据重新生成缓存。

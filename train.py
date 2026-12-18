import json
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")   #不弹窗口的后端，必须在import pyplot前面调用
import matplotlib.pyplot as plt
import numpy as np         

from augment import (make_transform, random_brightness, random_hflip, random_rotation, random_shift)
from dataset import TeaDataset, iterate_batches
from layers import SmallCNN, SoftmaxCrossEntropy
from normalize import load_norm_stats, normalize_batch
from optim import SGD

CACHE_DIR = Path(__file__).resolve().parent / "cache" 
OUT_DIR = Path(__file__).resolve().parent / "outputs"
NUM_CLASSES = 7
BATCH_SIZE = 16
LR = 0.003
MOMENTUM = 0.9       #动量系数
WEIGHT_DECAY = 1e-4   #L2正则化系数
EPOCHS = 45
LR_DECAY = 0.5    #每次衰减的倍率
DECAY_EVERY = 10   #每几轮衰减一次
DECAY_UNTIL = 20

def train_one_epoch(model, loss_fn, ds, mean, std, rng, batch_size, optimizer):  
    #loss_fn 是SoftmaxCrossEntropy对象,包含损失层，算loss缓存probs,ds是数据集对象;mean均值,std标准差，两者均为(3,)
    total_loss = 0.0    #累加器 
    total_correct = 0
    total_count = 0

    for images, labels in iterate_batches(ds, batch_size=batch_size, rng=rng):   
        #images 是(B,192,144,3)的uint8， labels是(B,)的int64 
        x = normalize_batch(images, mean, std)

        logits = model.forward(x)   #(B,7)
        loss = loss_fn.forward(logits, labels)  #标量，是batch平均交叉熵

        dlogits = loss_fn.backward()   #损失对logits的梯度，(B,7)
        grads = model.backward(dlogits)  #返回字典，键和model.parameters一一对应
        assert set(grads) == set(model.parameters()), (
            f"梯度键和参数键不一致: {set(grads) ^ set(model.parameters())}"
        )      #断言，比较两边的参数，layers里面加了第三层在这里忘加第三层的教训
        optimizer.step(grads)

        n = len(labels)   #batch样本数
        total_loss += float(loss) * n
        total_correct += int((logits.argmax(axis=1) == labels).sum())  #取每一行分数最高类型并与label比较
        total_count += n

    return total_loss / total_count, total_correct / total_count  #loss, accuracy

def evaluate(model, loss_fn, ds, mean, std, batch_size=32):
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for images, labels in iterate_batches(ds, batch_size=batch_size, shuffle=False):
        x = normalize_batch(images, mean, std)  #标准化+转NCHW+转C连续
        logits = model.forward(x, training=False)  #关闭dropout
        loss = loss_fn.forward(logits, labels)

        n = len(labels)
        total_loss += float(loss) * n
        total_correct += int((logits.argmax(axis=1) == labels).sum())
        total_count += n

    return total_loss / total_count, total_correct / total_count

def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)  #后者是epoch数， history是字典

    plt.figure(figsize=(10,4)) #新建一张10*4的画布

    plt.subplot(1, 2, 1)  #1行2列，取第一个,左边画loss
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()   
    plt.title("Loss")  

    plt.subplot(1, 2, 2)  #1行2列，取第二个，右边画accuracy
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()   #显示图例
    plt.title("Accuracy")  

    plt.tight_layout()   #自动调整子图间距
    plt.savefig(path, dpi=150)   #保存成png，dots per inch
    plt.close()

def collect_predictions(model, ds, mean, std, batch_size=32):  #收集样本的真实标签和预测类别
    y_true = []
    y_pred = []

    for images, labels in iterate_batches(ds, batch_size=batch_size, shuffle=False):   #shuffle = False保证顺序固定
        x = normalize_batch(images, mean, std)
        pred = model.forward(x, training=False).argmax(axis=1)   #取每行最大logit作为预测

        y_true.append(labels)
        y_pred.append(pred)

    return np.concatenate(y_true), np.concatenate(y_pred)

def confusion_matrix(y_true, y_pred, num_classes):   #建一个零矩阵，行是真实类别， 列是预测类别
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)  #parents 为真时允许创建多级目录

    mean, std = load_norm_stats(CACHE_DIR)   #读取训练集的mean和std
    train_tf = make_transform([random_hflip, random_brightness], seed=0)  #训练集的增强(翻转，亮度)
    train_ds = TeaDataset("train", cache_dir=CACHE_DIR, transform=train_tf) 
    val_ds = TeaDataset("val", cache_dir=CACHE_DIR, transform=None)  #验证集

    model = SmallCNN(num_classes=NUM_CLASSES, rng=np.random.default_rng(0))  
    loss_fn = SoftmaxCrossEntropy()   #损失层
    eval_loss_fn = SoftmaxCrossEntropy()  
    rng = np.random.default_rng(0)    #打乱batch顺序，和模型初始化，增强的随机是独立的

    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [],}
    best_acc = -1.0     #保证第一轮被保存

    optimizer = SGD(   
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, loss_fn, train_ds, mean, std, rng, BATCH_SIZE, optimizer)
        val_loss, val_acc = evaluate(model, eval_loss_fn, val_ds, mean, std)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"epoch{epoch:02d} | lr {optimizer.lr:.5f} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f}"
        )

        if val_acc > best_acc:    #验证集准确率提高时才保存
            best_acc = val_acc
            np.savez(
                OUT_DIR / "best_model.npz", 
                **{
                    name: param.copy()
                    for name, param in model.parameters().items()
                },
            )
            print(f" -> 保存最佳模型(val acc = {best_acc:.3f})")

        np.savez(OUT_DIR / "history.npz", **history)

        if epoch % DECAY_EVERY == 0 and epoch <= DECAY_UNTIL:
            optimizer.decay_lr(LR_DECAY)

    plot_curves(history, OUT_DIR / "curves.png")   

    with np.load(OUT_DIR / "best_model.npz") as best:
        for name, param in model.parameters().items():
            param[...] = best[name]  #省略号索引表示整个数组赋值，拷贝

    train_clean = TeaDataset("train", cache_dir=CACHE_DIR, transform=None)
    train_clean_loss, train_clean_acc = evaluate(model, eval_loss_fn, train_clean, mean, std)
    print("clean train loss/acc:", train_clean_loss, train_clean_acc)

    y_true, y_pred = collect_predictions(model, val_ds, mean, std)
    cm = confusion_matrix(y_true, y_pred, NUM_CLASSES)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    with open(CACHE_DIR / "class_names.json", encoding="utf-8") as f:  #读类别名
        class_names = json.load(f)

    print("\nbest val accuracy:", (y_true == y_pred).mean())
    print("confusion matrix:\n", cm)
    print("per-class recall:")
    for name, r in zip(class_names, recall):    #配对名字和召回率
        print(f"  {name:<28} {r:.3f}")          #名字左对齐28格

    np.savez(OUT_DIR / "val_confusion.npz", cm=cm, recall=recall)   #保存混淆矩阵和召回率
            

if __name__ == "__main__":
    print(datetime.now())
    main()
    print(datetime.now())
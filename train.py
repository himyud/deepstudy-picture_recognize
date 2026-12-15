import numpy as np

from pathlib import Path

from datetime import datetime

from augment import make_transform, random_brightness, random_hflip
from dataset import TeaDataset, iterate_batches
from layers import SmallCNN, SoftmaxCrossEntropy
from normalize import load_norm_stats, normalize_batch

CACHE_DIR = Path(__file__).resolve().parent / "cache" 
NUM_CLASSES = 7
BATCH_SIZE = 16
LR = 0.005
EPOCHS = 10

def train_one_epoch(model, loss_fn, ds, mean, std, rng, batch_size, lr):  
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

        for name, param in model.parameters().items():
            param -= lr * grads[name]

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
        logits = model.forward(x)
        loss = loss_fn.forward(logits, labels)

        n = len(labels)
        total_loss += float(loss) * n
        total_correct += int((logits.argmax(axis=1) == labels).sum())
        total_count += n

    return total_loss / total_count, total_correct / total_count

def main():
    mean, std = load_norm_stats(CACHE_DIR)   #读取训练集的mean和std

    train_tf = make_transform([random_hflip, random_brightness], seed=0)  #训练集的增强(翻转和亮度)
    train_ds = TeaDataset("train", cache_dir=CACHE_DIR, transform=train_tf) 
    val_ds = TeaDataset("val", cache_dir=CACHE_DIR, transform=None)  #验证集

    model = SmallCNN(num_classes=NUM_CLASSES, rng=np.random.default_rng(0))  #打乱batch顺序，和模型初始化，增强的随机是独立的
    loss_fn = SoftmaxCrossEntropy()   #损失层
    rng = np.random.default_rng(0)    

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, loss_fn, train_ds, mean, std, rng, BATCH_SIZE, LR)
        val_loss, val_acc = evaluate(model, loss_fn, val_ds, mean, std)

        print(
            f"epoch{epoch:02d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f}"
        )

if __name__ == "__main__":
    print(datetime.now())
    main()
    print(datetime.now())
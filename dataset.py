from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent / "cache"

class TeaDataset:
    #索引式数据集

    def __init__(self, split, cache_dir=CACHE_DIR, transform=None):
        self.split = split  #train, test, val
        self.cache_dir = Path(cache_dir)
        self.x = np.load(self.cache_dir / f"X_{split}.npy", allow_pickle=False) #返回ndarray
        self.y = np.load(self.cache_dir / f"y_{split}.npy", allow_pickle=False) #pickle为true会反序列化可执行代码，显式写表明意图，默认为false，
        #反序列化:把二进制转化为py的对象
        self.transform = transform  #留给增强的接口

        assert len(self.x) == len(self.y), "x和y数量不一致"  #抛出错误

    def __len__(self):  #为什么要定义为这样而不是len(self) ?
        return len(self.y)

    def __getitem__(self, index):
        image = self.x[index]  #批处理时可以从中挑选图片？对！视图是什么？一个ndarray,联想c里面的联合,视图被改时原数组也会被改
        if self.transform is not None:   #用过transform就调用
            image = self.transform(image)
        label = int(self.y[index])    #把int64转换为原生的int,转转更干净
        return image, label

def iterate_batches(dataset, batch_size=32, shuffle=True, rng=None):  #shuffle表示打乱训练集,rng=None是随机数生成器参数
    #按batch逐个产出（image，label)
    n = len(dataset)  #调用dataset.__len__()拿到样本总数
    if rng is None:
        rng = np.random.default_rng()  #返回一个随机数生成器对象

    order = rng.permutation(n) if shuffle else np.arange(n)  #数组，长n，数字为0——n-1
    #哦我懂了，shuffle为真时就用打乱的，为假就用有序数列

    for start in range(0, n, batch_size):
        batch_idx = order[start:start + batch_size]  #切片，取这一批的下标
        pairs = [dataset[i] for i in batch_idx]      #列表推导式,为什么会调用一次__getitem__ ？因为它的双下划线
        images = [p[0] for p in pairs]     #把元组拆分成两个列表,元组结构(image, label),image是(192, 144, 3)的uint8，label是int
        labels = [p[1] for p in pairs]
        yield np.stack(images), np.asarray(labels, dtype=np.int64)  #可以保存进度的函数？局部变量，只在这一轮里面变化
        #stack()新增一个轴   asarray()把列表变成int64数组

if __name__ == "__main__":
    ds = TeaDataset("train")
    print("样本数:",len(ds))

    image, label = ds[0]  #ds[0]指向的是什么?调用__getitem__(0),返回缓存里第0个即(image, 0)
    print("单张:", image.shape, image.dtype, "label = ", label)

    rng = np.random.default_rng(42)   #随机数生成器
    for images, labels in iterate_batches(ds, batch_size=4, rng=rng):
        print("一个 batch:", images.shape, images.dtype,
                labels.shape, labels.dtype, labels)
        break






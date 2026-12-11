from pathlib import Path

import numpy as np

def load_norm_stats(cache_dir):  
    #从缓存目录读取训练集的通道均值和标准差
    cache_dir = Path(cache_dir)  #可能是字符串或path,所以先用这个统一输入
    with np.load(cache_dir / "norm_stats.npz") as stats:
        mean = stats["mean"].astype(np.float32)  #类似字典的映射对象,astype保证类型一致
        std = stats["std"].astype(np.float32)
    return mean, std

def normalize_batch(images, mean, std):
    #uint8 NHWC -> float32 NCHW, 并按通道标准化
    x = images.astype(np.float32) / 255.0  #float32显式写提升易读性
    x = (x - mean) / std   #用到了广播,x是(B,H,W,3),mean是(3,),mean被广播成(1,1,1,3)  从右往左对齐维度
    x = x.transpose(0, 3, 1, 2)  #(B,H,W,3) -> (B,3,H,W)
    return np.ascontiguousarray(x)  #把视图复制成c连续的内存布局
    #ascontiguousarray()新分配一块内存，逐个把元素按c顺序复制过去
    #C连续:像c的数组一样一个元素挨着一个
    #让后续im2col中处理更快更简单

if __name__ =="__main__" :
    from dataset import TeaDataset, iterate_batches

    cache_dir = Path(__file__).resolve().parent / "cache"
    mean, std = load_norm_stats(cache_dir)
    print("mean:", mean)
    print("std:", std)

    ds = TeaDataset("train")
    rng = np.random.default_rng(0)

    for images, labels in iterate_batches(ds, batch_size=8, rng=rng):
        x = normalize_batch(images, mean, std)
        print("输入:", images.shape, images.dtype)
        print("输出:", x.shape, x.dtype)
        print("通道均值:", x.mean(axis=(0, 2, 3)))  #对0，2，3轴求平均
        print("通道标准差:", x.std(axis=(0, 2, 3)))
        print("C 连续:", x.flags["C_CONTIGUOUS"])  #检查内存连续与否
        break

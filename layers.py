import numpy as np

def im2col(x, kernel_size, stride=1, padding=0):
    #(N,C,H,W) -> (N, C*K*K, H_OUT*W_OUT)   
    N, C, H, W = x.shape  #batch, 通道， 高， 宽
    K = kernel_size   #卷积核的边长

    H_out = (H + 2 * padding - K) // stride + 1
    W_out = (W + 2 * padding - K) // stride + 1

    if padding > 0:  #判断需不需要补边
        x = np.pad(
            x, 
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )   #第二个参数是每个轴前后要补多少的元组

    cols = np.empty((N, C, K, K, H_out, W_out), dtype=x.dtype)  #不初始化的分配数组,6维

    for kh in range(K):
        for kw in range(K):
            cols[:, :, kh, kw, :, :] = x[
                :, 
                :,                                #表示N和C全取
                kh:kh + H_out * stride:stride,    #带步长的切片,从kh行开始，每stride行取一个，共取出H_out个
                kw:kw + W_out * stride:stride,    
            ]  #kh是行偏移， kw是列偏移

    return cols.reshape(N, C * K * K, H_out * W_out), H_out, W_out    

class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, rng=None):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        if rng is None:  
            rng = np.random.default_rng()

        fan_in = in_channels * kernel_size * kernel_size
        std = np.sqrt(2.0 / fan_in)  #He初始化

        self.weight = rng.normal(
            0.0,     #均值
            std,     #标准差
            size = (out_channels, in_channels, kernel_size, kernel_size),   #形状
        ).astype(np.float32)    
        self.bias = np.zeros(out_channels, dtype=np.float32)   #给每个输出通道设置独立偏置

    def forward(self, x):    
        N, C, H, W = x.shape
        assert C == self.in_channels, f"期望 {self.in_channels} 通道，实际 {C}"

        cols, H_out, W_out = im2col(
            x, self.kernel_size, self.stride, self.padding
        )
        w = self.weight.reshape(self.out_channels, -1)  #(0,c,k,k) -> (o, c*k*k)
        out = w @ cols
        out = out + self.bias[None, :, None]  
        #在bias形状(o,),[None, :, None]变成（1， 0， 1）， 广播到（N， O， L）的前后各加一个长度为1的轴
        return out.reshape(N, self.out_channels, H_out, W_out)

def naive_conv(x, weight, bias, stride=1, padding=0):
    #四重循环的朴素卷积，用于验证im2col
    N, C, H ,W = x.shape
    O, _, K, _ = weight.shape

    H_out = (H + 2 * padding - K) // stride + 1
    W_out = (W + 2 * padding - K) // stride + 1
    
    if padding > 0:
        x = np.pad(
            x, 
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )

    out = np.zeros((N, O, H_out, W_out), dtype=x.dtype)

    for n in range(N):
        for o in range(O):
            for oh in range(H_out):
                for ow in range(W_out):
                    patch = x[
                        n,
                        :,
                        oh * stride:oh * stride + K,
                        ow * stride:ow * stride + K,
                    ]
                    out[n, o, oh, ow] = np.sum(patch * weight[o]) + bias[o]   #注意是乘法而不是矩阵乘法，对应位置相乘

    return out

if __name__ == "__main__":
    from pathlib import Path

    from dataset import TeaDataset, iterate_batches
    from normalize import load_norm_stats, normalize_batch

    # 1.小输入：快速实现 vs 朴素实现
    rng = np.random.default_rng(0)
    x_small = rng.normal(size=(2, 3, 7, 6)).astype(np.float32) #batch, 通道， 高， 宽 = 2,3,7,6
    conv = Conv2D(3, 4, 3, stride=1, padding=1, rng=rng) #输入通道，输出通道,卷积核边长

    y_fast = conv.forward(x_small)
    y_slow = naive_conv(x_small, conv.weight, conv.bias,stride=1, padding=1 )

    print("小输入 fast:", y_fast.shape, y_fast.dtype)
    print("小输入 slow:", y_slow.shape, y_slow.dtype)
    print("allclose:", np.allclose(y_fast, y_slow, atol=1e-4))  #atol:绝对容差

    #2.真实batch:只看形状
    cache_dir = Path(__file__).resolve().parent / "cache"
    mean, std = load_norm_stats(cache_dir)

    ds = TeaDataset("train")
    for images, labels in iterate_batches(ds, batch_size=8, rng = np.random.default_rng(1)):
        x = normalize_batch(images, mean, std)
        conv = Conv2D(3, 8, 3, padding=1, rng=np.random.default_rng(2))
        y = conv.forward(x)
        print("真实batch:", x.shape, "->", y.shape)
        break

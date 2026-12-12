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
        self.cache = (cols, x.shape, H_out, W_out)   #缓存留给反向传播,x.shape用于获取通道,高,宽

        w = self.weight.reshape(self.out_channels, -1)  #(0,c,k,k) -> (o, c*k*k)
        out = w @ cols
        out = out + self.bias[None, :, None]  
        #在bias形状(o,),[None, :, None]变成（1， 0， 1）， 广播到（N， O， L）的前后各加一个长度为1的轴
        return out.reshape(N, self.out_channels, H_out, W_out)

class ReLU:
    def __init__(self):
        self.mask = None  #占位的来了

    def forward(self, x):
        self.mask = x > 0   #返回一个和x同形状的布尔数组,参与乘法时True = 1， False = 0
        #relu(x) = {x, (x >= 0)} U {0, (x < 0)},哇哇哇deepseek你真聪明
        return x * self.mask

class MaxPool2D:
    def __init__(self, kernel_size=2, stride=None):  #默认2*2池化
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride  #好聪明的写法，不传则默认和传入的边长一致
        self.argmax = None
        self.input_shape = None

    def forward(self, x):
        N, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride

        H_out = (H - K) // S + 1    #不能被整除时会丢掉最后一行
        W_out = (W - K) // S + 1

        windows = np.empty((N, C, K, K, H_out, W_out), dtype=x.dtype) #反正会填满，用empty还省了用zeros的初始化
        #把每个窗口的k*k个位置分开存后再压平
        for kh in range(K):
            for kw in range(K):
                windows[:, :, kh, kw, :, :] = x[
                    :,
                    :,
                    kh:kh + H_out * S:S,
                    kw:kw + W_out * S:S,
                ]

        windows = windows.reshape(N, C, K * K, H_out * W_out)  #把k,k合并成k*k,下一个轴同理
        self.argmax = windows.argmax(axis=2)   #找k*k里的最大值的下标
        self.input_shape = x.shape  #

        out = windows.max(axis=2)  #max返回的是值
        #out这里还是H_out * W_out,下一步还原成原本的,但是max返回H_out * W_out这一轴里的最大值，不是只有一个数吗，还原会变成什么样?
        return out.reshape(N, C, H_out, W_out)
    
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

    #ReLU小测试
    a = np.array([[-1.0, 2.0], [0.0, 3.0]], dtype=np.float32)
    print("ReLU:\n", ReLU().forward(a))

    #MaxPool小测试
    b = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)  #1batch，1通道，4 * 4矩阵
    pool = MaxPool2D(2)
    print("MaxPool:\n", pool.forward(b)[0, 0])
    '''(0 ,1 ,2 ,3 ,
        4 ,5 ,6 ,7 ,
        8 ,9 ,10,11,
        12,13,14,15)'''

    #真实batch的conv -> relu -> pool
    conv = Conv2D(3, 8, 3, padding=1, rng=np.random.default_rng(2))
    relu = ReLU()
    pool = MaxPool2D(2)

    y = conv.forward(x)
    y = relu.forward(y)
    y = pool.forward(y)
    print("conv+relu+pool:", x.shape, "->", y.shape)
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
        self.cache = None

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

        w = self.weight.reshape(self.out_channels, -1)  #(o,c,k,k) -> (o, c*k*k)
        out = w @ cols
        out = out + self.bias[None, :, None]  
        #在bias形状(o,),[None, :, None]变成（1， o， 1）， 广播到（N， O， L）的前后各加一个长度为1的轴
        return out.reshape(N, self.out_channels, H_out, W_out)

    def backward(self, dout):
        assert self.cache is not None, "backward前必须先forward"
        cols, input_shape, H_out, W_out = self.cache  #cols:(N,C*K*k,L), input_shape是(N,C,H,W)
        N, C, H, W = input_shape
        K = self.kernel_size
        S = self.stride
        P = self.padding

        dout_flat = dout.reshape(N, self.out_channels, -1)  #dout是(N,O,H_out,W_out),压成(N,O,L)

        db = dout_flat.sum(axis=(0, 2))  #偏置的梯度，对b[o]求导:把所有n和1的dout加起来。形状是(0,)

        w = self.weight.reshape(self.out_channels, -1)  #类似forward里面的压平顺序压成(o, C*k*k)
        dw = np.tensordot(dout_flat, cols, axes=([0, 2], [0, 2]))  #tensordot把dout_flat的第0轴和第2轴与cols的这两个轴对应相乘后求和
        #axis用于单个轴， axes用于多个数组的轴之间匹配
        dw = dw.reshape(self.weight.shape)  #把(o,C*k*k)还原成(o,C,K,K)，和self.weight同形状

        dcols = w.T @ dout_flat #w.t是(c*K*K, o),dout_flat是(N,O,L)，会被广播成(N,C*K*K,L)
        dcols = dcols.reshape(N, C, K, K, H_out, W_out) #(C*K*K) -> (C,K,K)

        dx_padded = np.zeros((N, C, H + 2 * P, W + 2 * P), dtype=dout.dtype)  #0初始化一个和"补边后同形状"的数组
        for kh in range(K):
            for kw in range(K):
                dx_padded[
                    :,
                    :,
                    kh:kh + H_out * S:S,
                    kw:kw + W_out * S:S,
                ] += dcols[:, :, kh, kw, :, :]   #积累梯度变化

        if P > 0:   
            dx = dx_padded[:, :, P:P + H, P:P + W]    #我不记得怎么通过padding来判断有没有补边了,讲讲呗
        else:
            dx = dx_padded

        return dx, dw, db   #输入， 权重， 偏置,  (后两者用于更新参数，前者用于往前继续传)

class ReLU:
    def __init__(self):
        self.mask = None  #占位的来了

    def forward(self, x):
        self.mask = x > 0   #返回一个和x同形状的布尔数组,参与乘法时True = 1， False = 0
        #relu(x) = max(0,  x)
        return np.maximum(x, 0)   #返回最大值

    def backward(self, dout):
        return dout * self.mask   #ReLU的导数是>0时是1， <0为0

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

        H_out = (H - K) // S + 1    #不能被整除时会丢掉最后一行和最后一列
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
        self.input_shape = x.shape  #反向传播时用来还原dx的形状

        out = windows.max(axis=2)  #max返回的是值
        #out这里还是H_out * W_out,下一步还原成原本的
        #max返回H_out * W_out这一轴里的最大值，总共有N*C*L个,L是H_out*W_out
        return out.reshape(N, C, H_out, W_out)

    def backward(self, dout):
        N, C, H, W = self.input_shape  #保存原始数据
        K = self.kernel_size
        S = self.stride

        H_out = (H - K) // S + 1  #确保窗口数量能对的上
        W_out = (W - K) // S + 1

        dout_flat = dout.reshape(N, C, H_out * W_out)  #依旧（N,C,H_out,W_out)->(N,C,L)
        dwins = np.zeros((N, C, K * K, H_out * W_out), dtype=dout.dtype)  #窗口内的梯度,

        for k in range(K * K):
            dwins[:, :, k, :] = dout_flat * (self.argmax == k)  #记录最大值

        dwins = dwins.reshape(N, C, K, K, H_out, W_out) #变成和windows一致，方便反向传播

        dx = np.zeros((N, C, H, W), dtype=dout.dtype)  #输入梯度置0
        for kh in range(K):
            for kw in range(K):
                dx[
                    :,
                    :,
                    kh:kh + H_out * S:S,
                    kw:kw + W_out * S:S,
                ] += dwins[:, :, kh, kw, :, :]  #最大值只出现一次，但+=更通用，所以就这样了

        return dx
    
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

def numeric_grad(f, param, eps=1e-3):
    #中心差分近似param的梯度，只用于小张量
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):  #按照c顺序生成所有下标元组
        old = param[idx]
        param[idx] = old + eps
        f_plus = f()
        param[idx] = old - eps
        f_minus = f()
        param[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * eps)  #中心差分计算导数
    return grad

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

    #数值梯度检查(小输入)
    rng = np.random.default_rng(3)
    x_ck = rng.normal(size=(2, 3, 7, 6)).astype(np.float32)
    conv_ck = Conv2D(3, 4, 3, stride=1, padding=1, rng=rng)

    out = conv_ck.forward(x_ck)
    dout = rng.normal(size=out.shape).astype(np.float32)

    dx, dw, db = conv_ck.backward(dout)
    print("dx/dw/db:",dx.shape, dw.shape, db.shape)

    def loss():
        return float(np.sum(conv_ck.forward(x_ck) * dout))  #标量损失，前向输出 * 上游梯度  依旧逐元素相乘

    num_dx = numeric_grad(loss, x_ck)
    num_dw = numeric_grad(loss, conv_ck.weight)
    num_db = numeric_grad(loss, conv_ck.bias)

    print("dx allclose:", np.allclose(dx, num_dx, atol=1e-2, rtol=1e-2))
    print("dw allclose:", np.allclose(dw, num_dw, atol=1e-2, rtol=1e-2))
    print("db allclose:", np.allclose(db, num_db, atol=1e-2, rtol=1e-2))

    #ReLU / MaxPool 反向形状
    a = rng.normal(size=(2, 3, 4, 4)).astype(np.float32)

    relu = ReLU()
    ra = relu.forward(a)
    print("relu backward:", relu.backward(np.ones_like(ra)).shape)

    pool = MaxPool2D(2)
    pa = pool.forward(a)
    print("pool backward:", pool.backward(np.ones_like(pa)).shape)
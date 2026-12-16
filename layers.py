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

        w = self.weight.reshape(self.out_channels, -1)  #(O,c,k,k) -> (O, c*k*k)
        out = w @ cols
        out = out + self.bias[None, :, None]  
        #在bias形状(o,),[None, :, None]变成（1， o， 1）， 广播到（N， O， L）的前后各加一个长度为1的轴
        return out.reshape(N, self.out_channels, H_out, W_out)

    def backward(self, dout):
        assert self.cache is not None, "backward前必须先forward"
        cols, input_shape, H_out, W_out = self.cache  #cols:(N,C*K*K,L), input_shape是(N,C,H,W)
        N, C, H, W = input_shape
        K = self.kernel_size
        S = self.stride
        P = self.padding

        dout_flat = dout.reshape(N, self.out_channels, -1)  #dout是(N,O,H_out,W_out),压成(N,O,L)

        db = dout_flat.sum(axis=(0, 2))  #偏置的梯度，对b[o]求导:把所有n和l的dout加起来。形状是(O,)  out_channels

        w = self.weight.reshape(self.out_channels, -1)  #类似forward里面的压平顺序压成(O, C*k*k)
        dw = np.tensordot(dout_flat, cols, axes=([0, 2], [0, 2]))  #tensordot把dout_flat的第0轴和第2轴与cols的这两个轴对应相乘后求和
        #axis指定操作的轴， tensordot里axes用于两个数组的轴之间匹配
        dw = dw.reshape(self.weight.shape)  #把(O,C*k*k)还原成(O,C,K,K)，和self.weight同形状

        dcols = w.T @ dout_flat #w.t是(c*K*K, O),dout_flat是(N,O,L)，会被广播成(N,C*K*K,L)
        dcols = dcols.reshape(N, C, K, K, H_out, W_out) #(C*K*K) -> (C,K,K)

        dx_padded = np.zeros((N, C, H + 2 * P, W + 2 * P), dtype=dout.dtype)  #0初始化一个和"补边后同形状"的数组
        for kh in range(K):
            for kw in range(K):
                dx_padded[
                    :,
                    :,
                    kh:kh + H_out * S:S,
                    kw:kw + W_out * S:S,
                ] += dcols[:, :, kh, kw, :, :]   #累加梯度变化

        if P > 0:   
            dx = dx_padded[:, :, P:P + H, P:P + W]    #P>0时形状是(N, C, H+2P, W+2P),最外面一圈是补的0，所以计算梯度时不全部读取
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
        return dout * self.mask   #ReLU的导数是>0时是1， <=0为0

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

        windows = windows.reshape(N, C, K * K, H_out * W_out)  #把k,k合并成k*k,(H_out,W_out)合并成L
        self.argmax = windows.argmax(axis=2)   #找k*k里的最大值的下标
        self.input_shape = x.shape  #反向传播时用来还原dx的形状

        out = windows.max(axis=2)  #max返回的是值
        #out这里还是H_out * W_out,下一步还原成原本的
        #max返回H_out * W_out这一轴里的最大值，总共有N*C*L个,L是H_out*W_out
        return out.reshape(N, C, H_out, W_out)

    def backward(self, dout):
        N, C, H, W = self.input_shape  #取出forward保存的输入形状
        K = self.kernel_size
        S = self.stride

        H_out = (H - K) // S + 1  #确保窗口数量能对的上
        W_out = (W - K) // S + 1

        dout_flat = dout.reshape(N, C, H_out * W_out)  #依旧（N,C,H_out,W_out)->(N,C,L)
        dwins = np.zeros((N, C, K * K, H_out * W_out), dtype=dout.dtype)  #窗口内的梯度,

        for k in range(K * K):
            dwins[:, :, k, :] = dout_flat * (self.argmax == k)  #保留上游梯度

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

class GlobalAvgPool2D:
    def __init__(self):
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape   #记住(N,C,H,W)
        return x.mean(axis=(2, 3))   #对H和W轴求平均,该通道变成一个轴

    def backward(self, dout):
        N ,C, H, W = self.input_shape
        grad = dout[:, :, None, None] / ( H * W )   #得到每个像素该分配的值
        return np.broadcast_to(grad, self.input_shape).copy()   #(N,C,1,1)广播成(N,C,H,W),但是是视图，copy把他变成可写的数组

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
        f_plus = f()   #f是传入的闭包，返回当前参数下的标量损失
        param[idx] = old - eps
        f_minus = f()
        param[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * eps)  #中心差分计算导数
    return grad

class Flatten:
    #仅用于(N,C,H,W) <-> (N,C*H*W)
    def __init__(self):
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape #前向传播时用于记住原始形状
        return x.reshape(x.shape[0], -1)  #第一维不动，后面所有维度相乘

    def backward(self, dout):
        return dout.reshape(self.input_shape)

class Linear:
    def __init__(self, in_features, out_features, rng=None):
        self.in_features = in_features     #输入特征数
        self.out_features = out_features   #输出特征数

        if rng is None:
            rng = np.random.default_rng()

        std = np.sqrt(2.0 / in_features)         #He初始化
        self.weight = rng.normal(       
            0.0,
            std,                         
            size=(in_features, out_features)     
        ).astype(np.float32)
        self.bias = np.zeros(out_features, dtype=np.float32)
        self.cache = None               

    def forward(self, x):
        self.cache = x     #x是(N,in),weight是(in,out)
        return x @ self.weight + self.bias

    def backward(self, dout):
        assert self.cache is not None, "backward 前必须先 forward"
        x = self.cache
        dx = dout @ self.weight.T   #(N, out) @ (out, in) -> (N,in)
        dw = x.T @ dout             #(in,N) @ (N,out) -> (in,out)
        db = dout.sum(axis=0)       #对batch求和 -> (out,)
        return dx, dw, db

class SoftmaxCrossEntropy:   
    #交叉熵损失L = -log p_y = -z_y + log(Σ_j exp(z_j))
    def __init__(self):
        self.probs = None
        self.labels = None

    def forward(self, logits, labels):  #logits:最后一层的原始输出 (N,C),C是类别数, labels是(N,)的整数类别标签
        shifted = logits - logits.max(axis=1, keepdims=True)  #减去每行的最大值,防止出现inf,让最大logit变成0，keepdims参数用于让最大值保持(N,1)形状
        exp = np.exp(shifted)   #逐元素指数,e的shifted的次方
        probs = exp / exp.sum(axis=1, keepdims=True)  #每行除以该行的和，得到概率

        n = logits.shape[0]  #这里取出的是batch的样本个数
        loss = -np.log(probs[np.arange(n), labels] + 1e-12).mean()   #取负对数，再对batch求平均,加1e-12处理0  
        #arange用于生成等距序列，这里是生成0 - n-1,给每一个样本一个行号,用于取真实类别的概率
        #高级索引是用数组或列表当作下标，276的写法会按照这两个位置去配对，返回长度为n的一维数组，是拷贝,改动不影响原本数组

        self.probs = probs
        self.labels = labels
        return loss

    def backward(self):
        n = self.probs.shape[0]  
        dlogits = self.probs.copy()   #复制probs
        dlogits[np.arange(n), self.labels] -= 1.0    #为什么是减1.0,帮我复习一下交叉熵损失
        dlogits /= n
        return dlogits

class SmallCNN:
    def __init__(self, num_classes=7, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        self.conv1 = Conv2D(3, 8, 3, padding=1, rng=rng)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(2)

        self.conv2 = Conv2D(8, 16, 3, padding=1, rng=rng)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(2)

        self.conv3 = Conv2D(16, 32, 3, padding=1, rng=rng)
        self.relu3 = ReLU()
        self.pool3 = MaxPool2D(2)

        self.gap = GlobalAvgPool2D()
        self.fc = Linear(32, num_classes, rng=rng)

    def forward(self, x):
        x = self.conv1.forward(x)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)

        x = self.conv2.forward(x)
        x = self.relu2.forward(x)
        x = self.pool2.forward(x)

        x = self.conv3.forward(x)
        x = self.relu3.forward(x)
        x = self.pool3.forward(x)

        x = self.gap.forward(x)
        return self.fc.forward(x)

    def backward(self, dout):
        dx, dw_fc, db_fc = self.fc.backward(dout)
        dx = self.gap.backward(dx)

        dx = self.pool3.backward(dx)
        dx = self.relu3.backward(dx)
        dx, dw_conv3, db_conv3 = self.conv3.backward(dx)

        dx = self.pool2.backward(dx)
        dx = self.relu2.backward(dx)
        dx, dw_conv2, db_conv2 = self.conv2.backward(dx)

        dx = self.pool1.backward(dx)
        dx = self.relu1.backward(dx)
        dx, dw_conv1, db_conv1 = self.conv1.backward(dx)

        return {
            "conv1_w" : dw_conv1,
            "conv1_b": db_conv1,
            "conv2_w": dw_conv2,
            "conv2_b": db_conv2,
            "conv3_w": dw_conv3,
            "conv3_b": db_conv3,
            "fc_w": dw_fc,
            "fc_b": db_fc,
        }        

    def parameters(self):
        return {
            "conv1_w": self.conv1.weight, "conv1_b":self.conv1.bias,
            "conv2_w": self.conv2.weight, "conv2_b":self.conv2.bias,
            "conv3_w": self.conv3.weight, "conv3_b":self.conv3.bias,
            "fc_w": self.fc.weight, "fc_b": self.fc.bias,
        }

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

    # 小网络前向/反向
    model = SmallCNN(num_classes=7, rng=np.random.default_rng(4))
    logits = model.forward(x)
    print("logits:", logits.shape)

    loss_fn = SoftmaxCrossEntropy()
    loss = loss_fn.forward(logits, labels)
    print("loss:", float(loss))

    dlogits = loss_fn.backward()
    grads = model.backward(dlogits)

    for name, param in model.parameters().items():
        print(name, param.shape, "grad", grads[name].shape)

    # Linear 数值梯度检查
    rng = np.random.default_rng(5)
    lin = Linear(5, 3, rng=rng)
    xl = rng.normal(size=(4, 5)).astype(np.float32)
    outl = lin.forward(xl)
    doutl = rng.normal(size=outl.shape).astype(np.float32)

    dxl, dwl, dbl = lin.backward(doutl)

    def loss_l():
        return float(np.sum(lin.forward(xl) * doutl))

    print("linear dx:", np.allclose(dxl, numeric_grad(loss_l, xl), atol=1e-2, rtol=1e-2))
    print("linear dw:", np.allclose(dwl, numeric_grad(loss_l, lin.weight), atol=1e-2, rtol=1e-2))
    print("linear db:", np.allclose(dbl, numeric_grad(loss_l, lin.bias), atol=1e-2, rtol=1e-2))



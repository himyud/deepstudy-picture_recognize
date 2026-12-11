import numpy as np

def random_hflip(image, rng, p=0.5):  #uint8数组， 随机数生成器， 翻转概率
    #以概率p水平翻转，返回新数组，不改输入
    if rng.random() < p:    #返回一个[0,1)之间的浮点数,<p则翻转
        return np.flip(image, axis=1).copy()  #数组是(高，宽，通道)，axis决定沿哪个轴翻转,如axis = 1则左右翻转
    return image

def random_brightness(image, rng, max_delta=0.1):  #第三个参数限制最大亮度变化
    #随机调整亮度，返回uint8新数组
    factor = 1.0 + rng.uniform(-max_delta, max_delta)  #返回[-0.1, 0.1)之间的均匀随机浮点数，变[0.9,1.1)   
    out = image.astype(np.float32) * factor  #先复制成浮点数组，然后乘法按比例缩放三通道
    #float32相比float64够用还节省内存，
    out = np.clip(np.round(out), 0, 255) #clip把范围控制好，限制在0-255
    return out.astype(np.uint8)  #转换uint8

def make_transform(funcs, seed=None):  #串联数据增强,funcs是列表/元组,存放函数对象(真神奇), 后者表示不固定种子 
    #把(image， rng) -> image的函数串成image -> image 的transform
    rng = np.random.default_rng(seed)  #创建一个随机数生成器

    def transform(image):   #闭包:定义在函数里的函数，并且引用了外层函数的变量
        for f in funcs:    #按列表顺序依次调用函数
            image = f(image, rng)
        return image

    return transform

if __name__ == "__main__" :
    from dataset import TeaDataset

    train_tf = make_transform([random_hflip, random_brightness], seed=0)
    ds = TeaDataset("train", transform=train_tf)

    original = ds.x[0].copy()  #先存一份原图
    img1, y1 = ds[0]    #连续调用两次，因增强随机所以大概率不同
    img2, y2 = ds[0]

    print("标签", y1, y2)
    print("两次图像相同:", np.array_equal(img1, img2))  #对图像整体进行对比,返回布尔值
    print("平均像素:", np.abs(img1.astype(np.int16) - img2.astype(np.int16)).mean())
    #先转换成有符号的int16再进行相减防止回绕,abs先取绝对值，然后mean对(192 * 144 * 3)个元素求平均值
    print("缓存未被修改", np.array_equal(original, ds.x[0]))
import numpy as np

class SGD:
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.params = params    #model.parameters()返回的字典放在这
        self.lr = lr
        self.momentum = momentum    #动量系数
        self.weight_decay = weight_decay     #L2正则系数,0表示不加权重衰减

        self.velocity = {
            name: np.zeros_like(param) for name, param in params.items()  #给每个参数建一个不同形状的零数组用来存动量
        }

    def step(self, grads):
        for name, param in self.params.items():  #遍历参数
            grad = grads[name]

            if self.weight_decay > 0 and name.endswith("_w"):   #只对权重加L2惩罚，不对偏置加
                grad = grad + self.weight_decay * param   #在梯度上加wd * w

            if self.momentum > 0:   #动量更新,减少来回震荡，增加同向速度
                self.velocity[name] = (
                    self.momentum * self.velocity[name] + grad
                )
                param -= self.lr * self.velocity[name]
            else:
                param -= self.lr * grad

    def decay_lr(self, factor):    #学习率衰减
        self.lr *= factor

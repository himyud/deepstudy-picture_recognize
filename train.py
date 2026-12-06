import numpy as np
from pathlib import Path

PICTURE_ROOT = Path(__file__).parent / 'data' / 'tea leaves' / 'chaye'
TRAIN_ROOT = PICTURE_ROOT / 'train' 
TEST_ROOT = PICTURE_ROOT / 'test'
VAL_ROOT = PICTURE_ROOT / 'val'

class neuralnetwork:
    def __init__(self):
        pass
    pass

    class convolution:
        def __init__(self, w, b, stride = 1, pad = 1):
            self.w = w
            self.b = b
            self.stride = stride
            self.pad = pad

        def forward(self, x):
            FN, c, FH, FW = self.W.shape
            N, C, H, W = x.shape
            out_h = int(1 + (H + 2 * self.pad - FH) / self.stride)
            out_w = int(1 + (W + 2 * self.pad - FW) / self.stride)

print("mulu",  PICTURE_ROOT)
print("Ucunzia:", PICTURE_ROOT.exists())
for p in PICTURE_ROOT.iterdir():
    print(p.name, "目录" if p.is_dir() else "文件")
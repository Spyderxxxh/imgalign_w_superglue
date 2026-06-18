## SuperGlue 对齐模块 (Standalone)

### 目录
```
superglue_align/
  alignment.py           # 对齐接口 (支持 sift/lightglue/superglue)
  models/
    superpoint.py        # SuperPoint 特征提取
    superglue.py         # SuperGlue 匹配
    matching.py          # 匹配工具
    utils.py             # 工具函数
    weights/
      superglue_outdoor.pth   # 室外场景权重
      superpoint_v1.pth        # SuperPoint 权重
```

### 用法

```python
import sys
sys.path.insert(0, '/path/to/superglue_align')
from alignment import ImageAligner
import cv2

base = cv2.imread('base.png')
cur  = cv2.imread('cur.png')

aligner = ImageAligner(method='superglue')
aligned, ref, H = aligner.align(cur, base)
# aligned: cur 对齐到 base 坐标系后的图像
```

### 依赖

- torch
- opencv-python
- numpy
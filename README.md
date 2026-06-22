## SuperGlue 对齐模块 (Standalone)

两层对齐管线:
- Layer 1: SuperGlue 全局 2D 单应对齐
- Layer 3: Per-ROI 模板匹配 + 亚像素精化

### 目录
```
superglue_align/
  alignment.py           # Layer 1: SuperGlue 全局对齐
  template_match.py      # Layer 3: Per-ROI 模板匹配 (亚像素)
  models/
    superpoint.py / superglue.py / ...
    weights/superglue_outdoor.pth / superpoint_v1.pth
```

### 用法

```python
import cv2
from alignment import ImageAligner
from template_match import align_and_crop

base = cv2.imread('base.png')
cur  = cv2.imread('cur.png')

# Layer 1+3 一键完成
aligner = ImageAligner(method='superglue')
base_roi, matched_roi, score, location = align_and_crop(
    base, cur, bbox=(100, 200, 50, 60), aligner=aligner
)
# score > 0.85 → 正常, < 0.6 → 疑似异常
```

### 依赖
- torch, opencv-python, numpy
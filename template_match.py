"""
Per-ROI 模板匹配 + 亚像素精化

来源: RobotAlgFuncTools.template_matching() + 优化
用法:
  from template_match import match_roi
  patch, score, location = match_roi(base_roi, source_enlarged)
"""

import cv2
import numpy as np


def _gray_convert(img):
    if len(img.shape) == 3:
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _xy_sobel(img):
    gx = cv2.Sobel(img, -1, 1, 0)
    gy = cv2.Sobel(img, -1, 0, 1)
    return cv2.addWeighted(gx, 0.5, gy, 0.5, 0)


def _quadratic_peak_2d(hood):
    """3×3 相关面 → 2D 二次曲面拟合 → 亚像素峰值 (dx, dy, refined_score)"""
    hood = np.asarray(hood, dtype=np.float64)
    if hood.shape != (3, 3):
        return 0.0, 0.0, float(hood.max())
    ys, xs = np.mgrid[-1:2, -1:2]
    A = np.column_stack([np.ones(9), xs.ravel(), ys.ravel(),
                         xs.ravel()**2, ys.ravel()**2, xs.ravel() * ys.ravel()])
    coeffs, _, _, _ = np.linalg.lstsq(A, hood.ravel(), rcond=None)
    a, bx, cy, d, e, f = coeffs
    M = np.array([[2 * d, f], [f, 2 * e]])
    rhs = np.array([-bx, -cy])
    try:
        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        dx, dy = np.linalg.solve(M, rhs) if abs(det) > 1e-10 else (0.0, 0.0)
    except np.linalg.LinAlgError:
        dx, dy = 0.0, 0.0
    dx = max(-1.0, min(1.0, dx))
    dy = max(-1.0, min(1.0, dy))
    refined = a + bx * dx + cy * dy + d * dx**2 + e * dy**2 + f * dx * dy
    return float(dx), float(dy), float(refined)


def match_roi(template, source_enlarged, match_by_edge=True, subpixel=True):
    """
    模板匹配: base ROI (template) → 对齐后扩大区域 (source) → 精定位

    对应生产代码 RobotAlg_ImageAlignment.py L277:
      matched_roi, matched_val, matched_location = template_matching(...)

    Args:
        template:        基准小图 [H,W] or [H,W,3] (base ROI)
        source_enlarged: 扩大后的对齐图 (enlarged ROI)
        match_by_edge:   用 Sobel 边缘还是原始灰度
        subpixel:        亚像素精化 (精度 ~0.08px vs 0.48px)

    Returns:
        matched_patch:  对齐后的 ROI [H,W] (与 template 同尺寸)
        max_val:        匹配分数 0~1 (越高越好)
        location:       {"matched_top": y, "matched_down": y+h,
                         "matched_left": x,  "matched_right": x+w}
    """
    th, tw = template.shape[0], template.shape[1]

    if match_by_edge:
        tmpl = _xy_sobel(_gray_convert(template))
        src  = _xy_sobel(_gray_convert(source_enlarged))
    else:
        tmpl = _gray_convert(template)
        src  = _gray_convert(source_enlarged)

    result = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    mx, my = max_loc

    # 亚像素精化
    if subpixel:
        rh, rw = result.shape
        y1, y2 = max(0, my - 1), min(rh, my + 2)
        x1, x2 = max(0, mx - 1), min(rw, mx + 2)
        hood = result[y1:y2, x1:x2]
        if hood.shape == (3, 3):
            dx, dy, refined = _quadratic_peak_2d(hood)
            if refined >= max_val:
                mx, my = mx + dx, my + dy
                max_val = refined

    mx_i, my_i = int(round(mx)), int(round(my))
    patch = source_enlarged[my_i:my_i + th, mx_i:mx_i + tw]

    return patch, float(max_val), {
        "matched_top": my_i, "matched_down": my_i + th,
        "matched_left": mx_i, "matched_right": mx_i + tw,
    }


def migrate_bbox(H, x, y, w, h):
    """
    将 base bbox 迁移到对齐后的 cur 图像上。

    Args:
        H:  SuperGlue homography (cur→base)
        x, y, w, h: base 图像上的 bbox

    Returns:
        (wx1, wy1, w_w, w_h): 对齐后图像上的迁移 bbox
    """
    corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
    corners_warped = cv2.perspectiveTransform(corners, H)
    wx1 = int(corners_warped[:, 0, 0].min())
    wy1 = int(corners_warped[:, 0, 1].min())
    wx2 = int(corners_warped[:, 0, 0].max())
    wy2 = int(corners_warped[:, 0, 1].max())
    return wx1, wy1, wx2 - wx1, wy2 - wy1


def align_and_crop(base_img, cur_img, bbox, aligner, expand=3):
    """
    完整对齐流程 (Layer 1+3):

    1. SuperGlue 全局对齐 → warped cur
    2. 标注迁移 → aligned bbox
    3. 扩大裁剪 + 模板匹配 → 精定位 ROI

    Args:
        base_img: 基准图像
        cur_img:  当前图像
        bbox:     (x, y, w, h) base 上的标注框
        aligner:  ImageAligner(method='superglue')
        expand:   扩大倍数 (默认 3×)

    Returns:
        base_roi, matched_roi, matched_score, matched_location
    """
    x, y, w, h = map(int, bbox)
    H_base, W_base = base_img.shape[:2]

    # ── Layer 1: 全局 SuperGlue ──
    aligned_cur, _, H = aligner.align(cur_img, base_img)
    if H is None:
        return None, None, 0.0, None

    # ── 标注迁移 ──
    wx1, wy1, w_w, w_h = migrate_bbox(H, x, y, w, h)

    # ── Layer 3: 扩大 + 模板匹配 ──
    factor = expand
    et = int(max(y - 0.5 * (factor - 1) * h, 0))
    ed = int(min(y + 0.5 * (factor + 1) * h, H_base))
    el = int(max(x - 0.5 * (factor - 1) * w, 0))
    er = int(min(x + 0.5 * (factor + 1) * w, W_base))

    base_roi = base_img[y:y + h, x:x + w]
    enlarged = aligned_cur[et:ed, el:er]

    if base_roi.size == 0 or enlarged.size == 0:
        return None, None, 0.0, None

    matched_roi, score, loc = match_roi(base_roi, enlarged)

    # 转回全局坐标
    location = {
        "matched_top": et + loc["matched_top"],
        "matched_down": et + loc["matched_down"],
        "matched_left": el + loc["matched_left"],
        "matched_right": el + loc["matched_right"],
    }

    return base_roi, matched_roi, score, location
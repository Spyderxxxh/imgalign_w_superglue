"""
Image Alignment Module (Enhanced)
二维图像对齐模块 — 针对静态铁路车辆巡检场景优化

支持后端：
- 'sift'      : 传统 SIFT/ORB + RANSAC (保留作为 fallback)
- 'lightglue' : SuperPoint + LightGlue + RANSAC (推荐)
- 'superglue' : SuperPoint + SuperGlue (预留接口)

设计考量：
- 铁路车辆金属表面纹理稀疏 → 深度学习特征 (SuperPoint) 优于手工特征 (SIFT)
- 重复结构多 (螺栓阵列) → LightGlue 的注意力匹配机制更鲁棒
- 静态机器人采集，位移小 → 可用更严格的 RANSAC 阈值
"""

import os
import sys
import shutil
import cv2
import numpy as np
import torch
from typing import Tuple, Optional


class ImageAligner:
    """
    支持多种配准后端的图像配准器。
    """

    def __init__(
        self,
        method: str = "lightglue",
        feature_detector: str = "SIFT",
        ransac_threshold: float = 3.0,
        border_mode: str = "constant",
        border_value: float = 0.0,
        device: Optional[str] = None,
        max_num_keypoints: int = 2048,
    ):
        """
        Args:
            method: 'sift', 'lightglue', 'superglue'
            feature_detector: SIFT/ORB (仅 method='sift' 时有效)
            ransac_threshold: RANSAC 重投影误差阈值 (像素)
            border_mode: warp 边界填充模式
            border_value: 边界填充值
            device: torch device, None 则自动选择 cuda/cpu
            max_num_keypoints: SuperPoint 最大特征点数
        """
        self.method = method
        self.ransac_threshold = ransac_threshold
        self.border_mode = self._parse_border_mode(border_mode)
        self.border_value = border_value
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_num_keypoints = max_num_keypoints

        if method == "sift":
            self._init_sift(feature_detector)
        elif method == "lightglue":
            self._init_lightglue()
        elif method == "superglue":
            self._init_superglue()
        else:
            raise ValueError(f"Unsupported alignment method: {method}")

    # ------------------------------------------------------------------
    # 初始化不同后端
    # ------------------------------------------------------------------

    def _init_sift(self, feature_detector: str):
        """初始化传统特征检测器。"""
        if feature_detector == "SIFT":
            self.detector = cv2.SIFT_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif feature_detector == "ORB":
            self.detector = cv2.ORB_create(nfeatures=2000)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            raise ValueError(f"Unsupported feature detector: {feature_detector}")

    def _prepare_lightglue_weights(self):
        """
        将本地 checkpoints/ 目录下的权重文件复制到 torch hub 缓存目录，
        避免 torch.hub.load_state_dict_from_url 从网络下载时卡住。
        """
        import torch.hub as hub

        cache_dir = os.path.join(hub.get_dir(), "checkpoints")
        os.makedirs(cache_dir, exist_ok=True)

        local_ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints")
        local_ckpt_dir = os.path.abspath(local_ckpt_dir)

        # 需要缓存的权重映射: (本地文件名, 缓存文件名)
        weight_files = [
            ("superpoint_v1.pth", "superpoint_v1.pth"),
            ("superpoint_lightglue_v0-1_arxiv.pth", "superpoint_lightglue_v0-1_arxiv.pth"),
        ]

        for local_name, cache_name in weight_files:
            local_path = os.path.join(local_ckpt_dir, local_name)
            cache_path = os.path.join(cache_dir, cache_name)
            if os.path.exists(local_path) and not os.path.exists(cache_path):
                shutil.copy2(local_path, cache_path)
                print(f"[ImageAligner] Cached weight: {local_name} -> {cache_path}")

    def _init_lightglue(self):
        """初始化 SuperPoint + LightGlue。"""
        try:
            from lightglue import LightGlue, SuperPoint
            from lightglue.utils import rbd
        except ImportError as e:
            raise ImportError(
                "LightGlue not installed. "
                "Please clone https://github.com/cvg/LightGlue and run `pip install -e .`"
            ) from e

        self._prepare_lightglue_weights()

        # 检查 LightGlue 权重是否已缓存
        import torch.hub as hub
        cache_dir = os.path.join(hub.get_dir(), "checkpoints")
        lg_weight_path = os.path.join(cache_dir, "superpoint_lightglue_v0-1_arxiv.pth")
        if not os.path.exists(lg_weight_path):
            raise FileNotFoundError(
                f"\n[ERROR] LightGlue 权重文件缺失: {lg_weight_path}\n"
                f"请下载 superpoint_lightglue_v0-1_arxiv.pth 并放到以下任一位置:\n"
                f"  1. {os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))}\n"
                f"  2. {cache_dir}\n"
                f"下载地址: https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth\n"
                f"下载后重命名为: superpoint_lightglue_v0-1_arxiv.pth\n"
            )

        print(f"[ImageAligner] Loading LightGlue on {self.device} ...")
        self.extractor = SuperPoint(max_num_keypoints=self.max_num_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)
        self._rbd = rbd  # remove batch dimension helper
        print("[ImageAligner] LightGlue ready.")

    def _init_superglue(self):
        """初始化 SuperPoint + SuperGlue (MagicLeap 版)。使用本地 models/ 目录。"""
        # 本地 models 目录 (与 alignment.py 同级)
        local_models = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        if local_models not in sys.path:
            sys.path.insert(0, local_models)

        try:
            from superpoint import SuperPoint
            from superglue import SuperGlue
        except ImportError as e:
            raise ImportError(
                f"无法从 {local_models} 导入 SuperPoint/SuperGlue，请确认代码完整。"
            ) from e

        # 检查权重文件 (本地 models/weights/)
        weights_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "weights")
        os.makedirs(weights_dir, exist_ok=True)
        outdoor_path = os.path.join(weights_dir, "superglue_outdoor.pth")
        indoor_path = os.path.join(weights_dir, "superglue_indoor.pth")
        if not os.path.exists(outdoor_path) and not os.path.exists(indoor_path):
            raise FileNotFoundError(
                f"\n[ERROR] SuperGlue 权重缺失。\n"
                f"请下载以下权重文件并放到 {weights_dir}:\n"
                f"  - superglue_outdoor.pth (推荐，铁路/室外场景)\n"
                f"  - superglue_indoor.pth (室内场景)\n"
                f"下载地址: https://github.com/magicleap/SuperGluePretrainedNetwork/tree/master/models/weights\n"
            )

        print(f"[ImageAligner] Loading SuperGlue on {self.device} ...")
        self._sg_superpoint = SuperPoint({
            'nms_radius': 4,
            'keypoint_threshold': 0.005,
            'max_keypoints': self.max_num_keypoints,
        }).eval().to(self.device)

        # 优先使用 outdoor 权重
        weights = 'outdoor' if os.path.exists(outdoor_path) else 'indoor'
        self._sg_matcher = SuperGlue({
            'weights': weights,
            'sinkhorn_iterations': 20,
            'match_threshold': 0.2,
        }).eval().to(self.device)
        print(f"[ImageAligner] SuperGlue ({weights}) ready.")

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def _parse_border_mode(self, mode: str) -> int:
        mapping = {
            "constant": cv2.BORDER_CONSTANT,
            "replicate": cv2.BORDER_REPLICATE,
            "reflect": cv2.BORDER_REFLECT,
        }
        return mapping.get(mode, cv2.BORDER_CONSTANT)

    def align(
        self,
        current_img: np.ndarray,
        reference_img: np.ndarray,
        current_roi: Optional[Tuple[int, int, int, int]] = None,
        reference_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        将当前图像（或ROI）对齐到基准图像（或ROI）。

        Args:
            current_img: 当前巡检图像 [H, W, 3] (BGR 或 RGB)
            reference_img: 历史基准图像 [H, W, 3]
            current_roi: (x, y, w, h) 当前图像ROI
            reference_roi: (x, y, w, h) 基准图像ROI

        Returns:
            aligned: 配准后的当前图像（与参考图像同尺寸）
            reference_cropped: 裁剪后的基准图像
            H_matrix: 单应性/仿射矩阵（若成功），否则 None
        """
        # 1. 裁剪 ROI
        if current_roi is not None:
            cx, cy, cw, ch = current_roi
            cur_crop = current_img[cy : cy + ch, cx : cx + cw]
        else:
            cur_crop = current_img.copy()

        if reference_roi is not None:
            rx, ry, rw, rh = reference_roi
            ref_crop = reference_img[ry : ry + rh, rx : rx + rw]
        else:
            ref_crop = reference_img.copy()

        H_matrix = None

        # 2. 根据后端选择配准方法
        if self.method == "lightglue":
            aligned, H_matrix = self._align_lightglue(cur_crop, ref_crop)
        elif self.method == "superglue":
            aligned, H_matrix = self._align_superglue(cur_crop, ref_crop)
        elif self.method == "sift":
            H_matrix = self._estimate_transform(cur_crop, ref_crop)
            if H_matrix is not None:
                aligned = cv2.warpPerspective(
                    cur_crop, H_matrix,
                    (ref_crop.shape[1], ref_crop.shape[0]),
                    borderMode=self.border_mode,
                    borderValue=self.border_value,
                )
            else:
                aligned = cv2.resize(cur_crop, (ref_crop.shape[1], ref_crop.shape[0]))
        else:
            aligned = cv2.resize(cur_crop, (ref_crop.shape[1], ref_crop.shape[0]))

        return aligned, ref_crop, H_matrix

    # ------------------------------------------------------------------
    # LightGlue 配准核心
    # ------------------------------------------------------------------

    def _align_lightglue(
        self, src: np.ndarray, dst: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        使用 SuperPoint + LightGlue 估计几何变换并 warp。

        Args:
            src: 待对齐图像 [H, W, 3]
            dst: 目标图像 [H, W, 3]

        Returns:
            aligned, H
        """
        # 转为灰度图并归一化为 torch tensor [1, 1, H, W]
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)

        src_t = torch.from_numpy(src_gray).float()[None, None].to(self.device) / 255.0
        dst_t = torch.from_numpy(dst_gray).float()[None, None].to(self.device) / 255.0

        # 提取特征 + 匹配
        with torch.no_grad():
            feats0 = self.extractor.extract(src_t)
            feats1 = self.extractor.extract(dst_t)
            matches01 = self.matcher({"image0": feats0, "image1": feats1})

        # 移除 batch 维度
        feats0, feats1, matches01 = [self._rbd(x) for x in [feats0, feats1, matches01]]

        # 获取匹配点坐标
        m_scores = matches01.get("scores", None)
        kpts0 = feats0["keypoints"][matches01["matches"][..., 0]]  # [M, 2]
        kpts1 = feats1["keypoints"][matches01["matches"][..., 1]]  # [M, 2]

        num_matches = len(kpts0)
        if num_matches < 4:
            print(f"[LightGlue] 匹配点不足 ({num_matches}), fallback to resize")
            return cv2.resize(src, (dst.shape[1], dst.shape[0])), None

        # 转到 CPU numpy 供 OpenCV 使用
        src_pts = kpts0.cpu().numpy().reshape(-1, 1, 2)
        dst_pts = kpts1.cpu().numpy().reshape(-1, 1, 2)

        # RANSAC 估计单应性矩阵
        H, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, self.ransac_threshold
        )

        inliers = int(mask.sum()) if mask is not None else 0
        print(f"[LightGlue] 匹配点={num_matches}, RANSAC内点={inliers}, "
              f"内点率={inliers / num_matches * 100:.1f}%")

        if H is None or inliers < 4:
            print("[LightGlue] RANSAC 失败, fallback to resize")
            return cv2.resize(src, (dst.shape[1], dst.shape[0])), None

        # Warp
        aligned = cv2.warpPerspective(
            src, H,
            (dst.shape[1], dst.shape[0]),
            borderMode=self.border_mode,
            borderValue=self.border_value,
        )
        return aligned, H

    # ------------------------------------------------------------------
    # SuperGlue 配准核心
    # ------------------------------------------------------------------

    def _align_superglue(
        self, src: np.ndarray, dst: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        使用 SuperPoint + SuperGlue 估计几何变换并 warp。

        Args:
            src: 待对齐图像 [H, W, 3]
            dst: 目标图像 [H, W, 3]

        Returns:
            aligned, H
        """
        # 转为灰度并归一化 [1, 1, H, W]
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)

        src_t = torch.from_numpy(src_gray).float()[None, None].to(self.device) / 255.0
        dst_t = torch.from_numpy(dst_gray).float()[None, None].to(self.device) / 255.0

        # 提取特征
        with torch.no_grad():
            pred0 = self._sg_superpoint({'image': src_t})
            pred1 = self._sg_superpoint({'image': dst_t})

        # 组装 SuperGlue 输入
        data = {
            'image0': src_t,
            'image1': dst_t,
            'keypoints0': pred0['keypoints'][0][None],  # [1, N, 2]
            'keypoints1': pred1['keypoints'][0][None],
            'descriptors0': pred0['descriptors'][0][None],  # [1, D, N]
            'descriptors1': pred1['descriptors'][0][None],
            'scores0': pred0['scores'][0][None],  # [1, N]
            'scores1': pred1['scores'][0][None],
        }

        # 匹配
        with torch.no_grad():
            pred = self._sg_matcher(data)

        # 解析匹配结果
        matches = pred['matches0'][0].cpu().numpy()  # [N], -1 表示未匹配
        match_scores = pred['matching_scores0'][0].cpu().numpy()
        kpts0 = pred0['keypoints'][0].cpu().numpy()  # [N, 2]
        kpts1 = pred1['keypoints'][0].cpu().numpy()  # [M, 2]

        valid = matches > -1
        if valid.sum() < 4:
            print(f"[SuperGlue] 有效匹配点不足 ({valid.sum()}), fallback to resize")
            return cv2.resize(src, (dst.shape[1], dst.shape[0])), None

        src_pts = kpts0[valid].reshape(-1, 1, 2)
        dst_pts = kpts1[matches[valid]].reshape(-1, 1, 2)

        # RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_threshold)
        inliers = int(mask.sum()) if mask is not None else 0
        num_matches = int(valid.sum())
        print(f"[SuperGlue] 匹配点={num_matches}, RANSAC内点={inliers}, "
              f"内点率={inliers / num_matches * 100:.1f}%")

        if H is None or inliers < 4:
            print("[SuperGlue] RANSAC 失败, fallback to resize")
            return cv2.resize(src, (dst.shape[1], dst.shape[0])), None

        aligned = cv2.warpPerspective(
            src, H,
            (dst.shape[1], dst.shape[0]),
            borderMode=self.border_mode,
            borderValue=self.border_value,
        )
        return aligned, H

    # ------------------------------------------------------------------
    # SIFT 传统配准（保留）
    # ------------------------------------------------------------------

    def _estimate_transform(
        self, src: np.ndarray, dst: np.ndarray
    ) -> Optional[np.ndarray]:
        """Estimate homography or affine transform between two images."""
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if len(src.shape) == 3 else src
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY) if len(dst.shape) == 3 else dst

        kp1, des1 = self.detector.detectAndCompute(src_gray, None)
        kp2, des2 = self.detector.detectAndCompute(dst_gray, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return None

        matches = self.matcher.knnMatch(des1, des2, k=2)

        good = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < 4:
            return None

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_threshold)
        return H


# ------------------------------------------------------------------------------
# 便捷的对比测试函数
# ------------------------------------------------------------------------------

def compare_alignment_methods(base_path: str, cur_path: str, out_dir: str = "./outputs/alignment_compare"):
    """
    对比 SIFT 与 LightGlue 在同一对图像上的配准效果，并保存可视化结果。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    base = cv2.imread(base_path)
    cur = cv2.imread(cur_path)
    if base is None or cur is None:
        raise FileNotFoundError(f"图像加载失败: {base_path} 或 {cur_path}")

    results = {}
    methods = ["sift", "lightglue", "superglue"]
    for method in methods:
        print(f"\n--- Testing {method} ---")
        try:
            aligner = ImageAligner(method=method)
            aligned, ref_crop, H = aligner.align(cur, base)
            results[method] = {"aligned": aligned, "ref": ref_crop, "H": H}
        except Exception as e:
            print(f"[ERROR] {method} failed: {e}")
            results[method] = None

    # 过滤掉失败的方法
    valid_methods = [m for m in methods if results[m] is not None]
    n_methods = len(valid_methods)
    if n_methods == 0:
        print("所有方法均失败")
        return

    # 可视化: 2 行 x (n_methods + 1) 列
    fig, axes = plt.subplots(2, n_methods + 1, figsize=(6 * (n_methods + 1), 12))
    if n_methods == 1:
        axes = axes.reshape(2, 2)
    fig.suptitle(f"Alignment Comparison\n{os.path.basename(base_path)}", fontsize=14)

    # Row 0: BASE + CUR
    axes[0, 0].imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("BASE")
    axes[0, 0].axis("off")

    for col, method in enumerate(valid_methods, start=1):
        axes[0, col].imshow(cv2.cvtColor(cur, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title("CUR (raw)")
        axes[0, col].axis("off")

    # Row 1: 各方法对齐结果 + 差异图
    for col, method in enumerate(valid_methods):
        aligned = results[method]["aligned"]
        ref = results[method]["ref"]

        axes[1, col].imshow(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
        H = results[method]["H"]
        title = f"{method.upper()}\nH={'OK' if H is not None else 'FAIL'}"
        axes[1, col].set_title(title)
        axes[1, col].axis("off")

    # 最后一个 column 放最佳方法的差异图（取 diff mean 最小的）
    best_method = min(valid_methods, key=lambda m: np.mean(np.abs(results[m]["aligned"].astype(np.float32) - results[m]["ref"].astype(np.float32))))
    best_diff = np.mean(np.abs(results[best_method]["aligned"].astype(np.float32) - results[best_method]["ref"].astype(np.float32)), axis=2)
    im = axes[1, n_methods].imshow(best_diff, cmap="hot", vmin=0, vmax=50)
    axes[1, n_methods].set_title(f"Best: {best_method.upper()} diff\nmean={best_diff.mean():.2f}")
    axes[1, n_methods].axis("off")
    plt.colorbar(im, ax=axes[1, n_methods], fraction=0.046)

    save_path = os.path.join(out_dir, f"compare_{os.path.basename(base_path)}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {save_path}")


if __name__ == "__main__":
    import os
    # Demo: 用真实数据测试
    data_root = "/media/ad/算法组3/天津缺陷识别"
    base = os.path.join(data_root, "缺陷点0920/thumb/17_630_1_TC101_头车半自动车钩1_1_01.jpg")
    cur = os.path.join(data_root, "缺陷点0929/thumb/17_616_1_TC101_头车半自动车钩1_1_01.jpg")

    if os.path.exists(base) and os.path.exists(cur):
        compare_alignment_methods(base, cur)
    else:
        print("真实数据路径不存在，跳过对比测试")

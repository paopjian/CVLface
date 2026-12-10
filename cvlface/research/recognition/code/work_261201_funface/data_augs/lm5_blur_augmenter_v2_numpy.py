"""GridSample v2 + 五点局部高斯模糊 (work_261201, 2026-11-28).

在 gridsample_v2_numpy 的随机仿射之前, 先按每张训练图自己的五个点做局部高斯模糊:
五个点各自独立以 prob 触发; 圆心取检测记录的点(换算到 112 对齐图上, 不抖动); 半径与强度 sigma
各自在给定范围内均匀随机; 圆内换成高斯模糊后的图, 边缘 feather 像素渐变过渡.

为什么放在仿射之前: 随机仿射会缩放/平移/旋转图像, 点的坐标也会跟着变; 先模糊再做仿射就不用变换点.
五点来自按 rec 行号对齐的旁路文件 (float32 [N, 5, 2], 像素中心坐标), 所以本增强需要数据集把行号
传进来: dataset/augment_dataset_v2.py 在 augmenter.needs_index 为真时调用 augment(sample, index).
动机: fibo 生成图比 34t 监控图干净, 在最关键的五官附近抹掉一部分细节, 让模型不过度依赖清晰五官.

输入: numpy array (H, W, 3) uint8 RGB (直接来自 TurboJPEG decode)
输出: 同 gridsample_v2_numpy, (numpy array (H, W, 3) uint8, theta tensor (2, 3))
"""
import math

import cv2
import numpy as np

from .gridsample_augmenter_v2_numpy import GridSampleAugmenterV2Numpy


_AXIS_GRIDS = {}       # half -> (X, Y) float32 坐标网格 (以窗口中心为原点), 按窗口大小缓存


def _axis_grids(half):
    grids = _AXIS_GRIDS.get(half)
    if grids is None:
        o = np.arange(-half, half + 1, dtype=np.float32)
        grids = (np.broadcast_to(o[None, :], (2 * half + 1, 2 * half + 1)),
                 np.broadcast_to(o[:, None], (2 * half + 1, 2 * half + 1)))
        _AXIS_GRIDS[half] = grids
    return grids


def blur_disc(img, cx, cy, radius, sigma, feather):
    """以 (cx, cy) 为圆心的一块补丁: 半径 radius 的圆内是高斯模糊 (sigma) 后的图, 圆外保持原样.

    返回 (补丁, (y0, y1, x0, x1)); 圆完全落在图外时返回 (None, None).
    模糊用 sepFilter2D 套同一个高斯核: 与 cv2.GaussianBlur 逐像素最多差 1, 但快约 4 倍
    (2026-11-28 card8 实测, cv2 4.13.0 的 GaussianBlur 对 56x56 的补丁要 0.12 ms, sepFilter2D 0.03 ms).
    """
    h, w = img.shape[:2]
    half = int(math.ceil(radius + feather / 2))
    pad = max(1, int(math.ceil(3 * sigma)))               # 模糊时向窗口外多取 3 sigma 的真实邻域
    xc, yc = int(math.floor(cx)), int(math.floor(cy))     # 窗口中心的整数像素
    x0, x1 = max(0, xc - half), min(w, xc + half + 1)
    y0, y1 = max(0, yc - half), min(h, yc + half + 1)
    if x0 >= x1 or y0 >= y1:
        return None, None
    roi = img[y0:y1, x0:x1]
    # 模糊的邻域从原图取 (四周各多取 pad), 只有真正碰到图像边界的那几侧才复制补边,
    # 这样和"整张图先模糊"的结果一致; 窗口本身比圆大一圈, 不用再往外扩
    bx0, bx1, by0, by1 = max(0, x0 - pad), min(w, x1 + pad), max(0, y0 - pad), min(h, y1 + pad)
    pl, pr, pt, pb = max(0, pad - x0), max(0, x1 + pad - w), max(0, pad - y0), max(0, y1 + pad - h)
    big = img[by0:by1, bx0:bx1]
    if pl or pr or pt or pb:
        big = cv2.copyMakeBorder(big, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    kernel = cv2.getGaussianKernel(2 * pad + 1, sigma, cv2.CV_32F)
    # 补边后的数组里, 窗口左上角固定在第 pad 行、第 pad 列 (窗口外的真实邻域和补边加起来正好 pad)
    blurred = cv2.sepFilter2D(big, -1, kernel, kernel)[pad:pad + roi.shape[0], pad:pad + roi.shape[1]]
    xs, ys = _axis_grids(half)                             # 以 (xc, yc) 为原点的整数坐标网格
    ry, rx = y0 - (yc - half), x0 - (xc - half)            # 裁掉窗口超出图像的部分
    xs = xs[ry:ry + roi.shape[0], rx:rx + roi.shape[1]]
    ys = ys[ry:ry + roi.shape[0], rx:rx + roi.shape[1]]
    dist = np.hypot(xs + (xc - cx), ys + (yc - cy))       # 每个像素到真实圆心 (cx, cy) 的距离
    mask = np.clip((radius + feather / 2 - dist) * (1.0 / feather), 0, 1)[..., None]
    patch = np.clip(roi.astype(np.float32) * (1 - mask) + blurred.astype(np.float32) * mask + 0.5, 0, 255)
    return patch.astype(np.uint8), (y0, y1, x0, x1)


class LM5BlurGridSampleAugmenterV2Numpy(GridSampleAugmenterV2Numpy):
    """先做五点局部模糊, 再走 gridsample_v2_numpy 的原流程."""

    needs_index = True                                     # 告诉数据集: augment 需要带上 rec 行号

    def __init__(self, aug_params, input_size=112):
        super().__init__(aug_params, input_size)
        p = aug_params['lm5_blur']
        self.pts_path = str(p['pts_path'])
        self.blur_prob = float(p.get('prob', 0.2))
        self.radius_range = (float(p.get('radius_min', 12.0)), float(p.get('radius_max', 15.0)))
        self.sigma_range = (float(p.get('sigma_min', 1.5)), float(p.get('sigma_max', 3.0)))
        self.feather = float(p.get('feather', 6.0))
        self._pts = None                                   # 旁路文件在 DataLoader 的 worker 进程里第一次用到时才打开

    def _points(self, index):
        if self._pts is None:
            self._pts = np.load(self.pts_path, mmap_mode='r')
        pts = np.asarray(self._pts[index], dtype=np.float32)
        return pts if np.isfinite(pts).all() else None

    def blur_five_points(self, sample, pts):
        """五个点各自独立判断是否模糊; 返回 (图, 实际模糊的点数). 没有任何点触发时原样返回 sample 本身."""
        out, n = sample, 0
        for cx, cy in pts:
            if np.random.random() >= self.blur_prob:
                continue
            radius = np.random.uniform(*self.radius_range)
            sigma = np.random.uniform(*self.sigma_range)
            if n == 0:
                out = sample.copy()
            patch, box = blur_disc(out, cx, cy, radius, sigma, self.feather)
            if patch is not None:
                y0, y1, x0, x1 = box
                out[y0:y1, x0:x1] = patch
            n += 1
        return out, n

    def augment(self, sample, index=None):
        """
        Args:
            sample: numpy array (H, W, 3) uint8, RGB
            index:  该图在训练 rec 里的行号 (用来取五点); 缺省时跳过五点模糊, 只做 gridsample
        Returns:
            (numpy array (H, W, 3) uint8, theta tensor (2, 3))
        """
        if index is not None:
            pts = self._points(index)
            if pts is not None:
                sample, _ = self.blur_five_points(sample, pts)
        return super().augment(sample)

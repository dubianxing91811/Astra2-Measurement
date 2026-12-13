
import numpy as np


def depth_to_mm(depth_image, depth_scale):
    """
    将原始深度图转换为毫米单位。
    """
    depth_mm = depth_image.astype(np.float32) * depth_scale
    depth_mm[depth_image == 0] = 0

    return depth_mm


def get_depth_at_pixel(depth_mm, u, v):
    """
    获取指定像素位置的深度值，单位 mm。
    """
    height, width = depth_mm.shape

    if not (0 <= u < width and 0 <= v < height):
        raise ValueError("像素坐标超出深度图范围")

    depth = float(depth_mm[v, u])

    if depth <= 0:
        return None

    return depth


def get_valid_depth_mask(depth_mm):
    """
    获取有效深度区域掩码。
    """
    return np.isfinite(depth_mm) & (depth_mm > 0)


def pixel_to_camera(u, v, z_mm, intrinsic):
    """
    将深度图像素坐标转换为相机坐标系下的三维坐标。

    u, v: 像素坐标
    z_mm: 深度值，单位 mm
    intrinsic: Astra 2 深度相机内参

    返回:
        (X, Y, Z)，单位 mm
    """

    if z_mm is None or z_mm <= 0:
        return None

    fx = intrinsic.fx
    fy = intrinsic.fy
    cx = intrinsic.cx
    cy = intrinsic.cy

    x_mm = (u - cx) * z_mm / fx
    y_mm = (v - cy) * z_mm / fy

    return x_mm, y_mm, z_mm

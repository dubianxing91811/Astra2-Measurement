import numpy as np
import pyorbbecsdk as ob


class PointCloudGenerator:
    """
    使用 Orbbec SDK PointCloudFilter 生成彩色点云。

    输入：
        已经启动的 OrbbecCamera 实例所获取的 SDK frameset

    输出：
        SDK PointsFrame
        XYZ 坐标数组，单位由 SDK 点云输出决定
        RGB 颜色数组，范围 0~1
    """

    def __init__(self):
        self.point_cloud_filter = ob.PointCloudFilter()
        self.point_cloud_filter.set_create_point_format(
            ob.OBFormat.RGB_POINT
        )

    @staticmethod
    def extract_xyz_rgb(points_frame):
        """
        从 RGB_POINT 格式提取 XYZ 和 RGB。

        每个点包含 6 个 float32：
        X, Y, Z, R, G, B
        """
        data = np.frombuffer(
            points_frame.get_data(),
            dtype=np.float32
        )

        if data.size % 6 != 0:
            raise RuntimeError(
                "RGB_POINT 数据长度异常，不能按 6 个 float32 解析"
            )

        data = data.reshape(-1, 6)

        xyz = data[:, 0:3].copy()
        rgb = data[:, 3:6].copy()

        # SDK 输出颜色为 0~255，转换为 Open3D 使用的 0~1
        rgb = np.clip(rgb / 255.0, 0.0, 1.0)

        return xyz, rgb

    def generate(self, frameset):
        """
        输入一组 RGB-D SDK frameset，生成彩色点云。

        注意：这里直接使用硬件 D2C 对齐后的 frameset，
        不额外执行 AlignFilter。
        """
        if frameset is None:
            return None

        depth_frame = frameset.get_depth_frame()
        color_frame = frameset.get_color_frame()

        if depth_frame is None or color_frame is None:
            return None

        if (
            depth_frame.get_width() != color_frame.get_width()
            or depth_frame.get_height() != color_frame.get_height()
        ):
            raise RuntimeError(
                "RGB 与 Depth 尺寸不一致，不能直接生成彩色点云"
            )

        point_cloud_frame = self.point_cloud_filter.process(frameset)

        if point_cloud_frame is None:
            return None

        points_frame = point_cloud_frame.as_points_frame()

        if points_frame is None:
            return None

        xyz, rgb = self.extract_xyz_rgb(points_frame)

        if len(xyz) != len(rgb):
            raise RuntimeError("XYZ 与 RGB 点数量不一致")

        return {
            "frame": point_cloud_frame,
            "points_frame": points_frame,
            "xyz": xyz,
            "rgb": rgb,
        }

    def save(self, path, result):
        """
        使用 Orbbec SDK 原生函数保存 PLY。
        保存完整点云，不在这里进行过滤。
        """
        if result is None:
            raise ValueError("没有可保存的点云数据")

        ob.save_point_cloud_to_ply(
            str(path),
            result["frame"]
        )

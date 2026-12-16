
import cv2
import numpy as np
import pyorbbecsdk as ob

from processing.depth_processing import (
    depth_to_mm,
    get_depth_at_pixel
)

from processing.coordinate import pixel_to_camera


class OrbbecCamera:


    def __init__(self):

        self.pipeline = ob.Pipeline()
        self.config = ob.Config()

        self.intrinsic = None
        self.depth_debug_printed = False

        # ROI 框选状态
        self.roi_start = None
        self.roi_end = None
        self.selected_roi = None
        self.drawing = False

        # 1. 获取 RGB 视频流配置
        color_profiles = self.pipeline.get_stream_profile_list(
            ob.OBSensorType.COLOR_SENSOR
        )

        color_profile = None

        for i in range(color_profiles.get_count()):
            p = color_profiles.get_stream_profile_by_index(i)
            v = p.as_video_stream_profile()

            if (
                v.get_width() == 1280
                and v.get_height() == 720
                and v.get_fps() == 30
                and p.get_format() == ob.OBFormat.RGB
            ):
                color_profile = p
                break

        if color_profile is None:
            raise RuntimeError("找不到 RGB 1280×720 @30 配置")

        # 2. 获取与 RGB 匹配的硬件 D2C 深度配置
        depth_profiles = self.pipeline.get_d2c_depth_profile_list(
            color_profile,
            ob.OBAlignMode.HW_MODE
        )

        depth_profile = None

        for i in range(depth_profiles.get_count()):
            p = depth_profiles.get_stream_profile_by_index(i)
            v = p.as_video_stream_profile()

            if (
                v.get_width() == 1600
                and v.get_height() == 1200
                and v.get_fps() == 30
                and p.get_format() == ob.OBFormat.Y16
            ):
                depth_profile = p
                break

        if depth_profile is None:
            raise RuntimeError("找不到匹配的 1600×1200 Y16 深度配置")

        # 3. 启用 RGB 和 Depth
        self.config.enable_stream(color_profile)
        self.config.enable_stream(depth_profile)

        # 4. 开启硬件 D2C 对齐
        self.config.set_align_mode(ob.OBAlignMode.HW_MODE)

        # 5. 启动相机
        self.pipeline.start(self.config)

        print("Astra 2 相机启动成功！")
        print("硬件 D2C 对齐已开启！")
        print("点击 Depth 窗口查询三维坐标，按 q 退出。")


    # ROI 鼠标回调
    def mouse_callback(self, event, x, y, flags, param):

        # 按下鼠标左键：开始框选
        if event == cv2.EVENT_LBUTTONDOWN:
            self.roi_start = (x, y)
            self.roi_end = (x, y)
            self.drawing = True
            self.selected_roi = None

        # 移动鼠标：更新矩形终点
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.roi_end = (x, y)

        # 松开鼠标左键：完成框选
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.roi_end = (x, y)
                self.drawing = False

                x1 = min(self.roi_start[0], self.roi_end[0])
                y1 = min(self.roi_start[1], self.roi_end[1])
                x2 = max(self.roi_start[0], self.roi_end[0])
                y2 = max(self.roi_start[1], self.roi_end[1])

                if x2 > x1 and y2 > y1:
                    self.selected_roi = (x1, y1, x2, y2)

    # 获取 RGB-D 数据
    def get_frames(self, return_frameset=False):

        frames = self.pipeline.wait_for_frames(1000)

        if frames is None:
            if return_frameset:
                return None, None, None, None
            return None, None, None

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if color_frame is None or depth_frame is None:
            if return_frameset:
                return None, None, None, None
            return None, None, None

        # 检查 RGB 和 Depth 是否已经完成对齐
        if (
            depth_frame.get_width() != color_frame.get_width()
            or depth_frame.get_height() != color_frame.get_height()
        ):
            raise RuntimeError("RGB 和 Depth 尺寸不一致，对齐可能未生效")

        # ---------------- RGB 图像 ----------------

        color_data = np.asanyarray(color_frame.get_data())

        color_image = color_data.reshape(
            color_frame.get_height(),
            color_frame.get_width(),
            3
        )

        color_image = cv2.cvtColor(
            color_image,
            cv2.COLOR_RGB2BGR
        )

        # ---------------- Depth 图像 ----------------

        depth_data = np.asanyarray(depth_frame.get_data())

        depth_image = depth_data.view(np.uint16).reshape(
            depth_frame.get_height(),
            depth_frame.get_width()
        )

        depth_scale = depth_frame.get_depth_scale()

        # ---------------- 获取相机内参 ----------------

        if self.intrinsic is None:

            profile = depth_frame.get_stream_profile()
            video_profile = profile.as_video_stream_profile()

            self.intrinsic = video_profile.get_intrinsic()

            print("\n========== 深度相机内参 ==========")
            print("fx:", self.intrinsic.fx)
            print("fy:", self.intrinsic.fy)
            print("cx:", self.intrinsic.cx)
            print("cy:", self.intrinsic.cy)

        # ---------------- 深度数据检查 ----------------

        if not self.depth_debug_printed:

            print("\n========== 深度数据检查 ==========")
            print("数据类型:", depth_image.dtype)
            print("图像尺寸:", depth_image.shape)
            print("最小值:", depth_image.min())
            print("最大值:", depth_image.max())
            print("非零像素数量:", np.count_nonzero(depth_image))
            print("总像素数量:", depth_image.size)
            print("Depth Scale:", depth_scale)

            self.depth_debug_printed = True

        if return_frameset:
            return color_image, depth_image, depth_scale, frames

        return color_image, depth_image, depth_scale





    def make_depth_display(self, depth_image, depth_scale):

        # 将原始深度数据转换为毫米
        depth_mm = depth_to_mm(depth_image, depth_scale)

        # 设置深度图显示范围，单位：mm
        min_depth = 500.0
        max_depth = 3000.0

        # 仅将显示范围内的有效深度用于颜色映射
        valid_mask = (
            np.isfinite(depth_mm)
            & (depth_mm >= min_depth)
            & (depth_mm <= max_depth)
        )

        # 创建归一化深度图
        depth_display = np.zeros(
            depth_image.shape,
            dtype=np.uint8
        )

        # 将 500~3000 mm 映射到 0~255
        scaled = (
            (depth_mm - min_depth)
            / (max_depth - min_depth)
            * 255.0
        )

        depth_display[valid_mask] = np.clip(
            scaled[valid_mask],
            0,
            255
        ).astype(np.uint8)

        # TURBO 伪彩色映射
        depth_color = cv2.applyColorMap(
            depth_display,
            cv2.COLORMAP_TURBO
        )

        # 无效深度及显示范围之外的区域设为黑色
        depth_color[~valid_mask] = (0, 0, 0)

        # 返回原始毫米深度数据和伪彩色显示图
        return depth_mm, depth_color



    # 主循环
    def run(self):

        cv2.namedWindow("Astra 2 - RGB")
        cv2.namedWindow("Astra 2 - Depth")

        cv2.setMouseCallback(
            "Astra 2 - RGB",
            self.mouse_callback
        )

        while True:

            color_image, depth_image, depth_scale = self.get_frames()

            if color_image is None:
                continue

            depth_mm, depth_display = self.make_depth_display(
                depth_image,
                depth_scale
            )

            # ---------------- 鼠标点击坐标查询 ----------------

            # ---------------- ROI 区域深度查询 ----------------

            # 创建显示副本
            color_display = color_image.copy()

            # 正在拖动鼠标时，显示临时矩形
            if self.drawing and self.roi_start is not None:

                cv2.rectangle(
                    color_display,
                    self.roi_start,
                    self.roi_end,
                    (0, 255, 0),
                    2
                )

            # 已经完成框选
            if self.selected_roi is not None:

                x1, y1, x2, y2 = self.selected_roi

                # 计算 ROI 矩形中心像素坐标
                center_u = (x1 + x2) // 2
                center_v = (y1 + y2) // 2

                # RGB 图像绘制矩形
                cv2.rectangle(
                    color_display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # 提取 ROI 对应的深度区域
                depth_roi = depth_mm[y1:y2, x1:x2]

                # 过滤无效深度
                valid_depth = depth_roi[
                    np.isfinite(depth_roi) & (depth_roi > 0)
                ]

                if valid_depth.size > 0:

                    # 使用中位数估计区域深度
                    median_depth = float(np.median(valid_depth))

                    # 组合 ROI 中心像素与区域深度中位数
                    roi_measurement = (
                        center_u,
                        center_v,
                        median_depth
                    )

                    # 将 ROI 中心像素和区域深度转换为三维坐标
                    x_mm, y_mm, z_mm = pixel_to_camera(
                        center_u,
                        center_v,
                        median_depth,
                        self.intrinsic
                    )

                    # 计算目标点到相机光心的直线距离
                    distance_mm = float(np.sqrt(
                        x_mm ** 2 + y_mm ** 2 + z_mm ** 2
                    ))

                    info4 = (
                        f"XYZ: ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm"
                    )

                    info5 = (
                        f"Distance: {distance_mm:.1f} mm"
                    )

                    info1 = (
                        f"Center: ({center_u}, {center_v})"
                    )

                    info2 = (
                        f"Median Depth: {median_depth:.1f} mm"
                    )

                    info3 = (
                        f"Valid Pixels: {valid_depth.size}"
                    )

                    text_color = (0, 255, 0)


                else:

                    median_depth = None
                    roi_measurement = None

                    info1 = (
                        f"Center: ({center_u}, {center_v})"
                    )

                    info2 = "Median Depth: Invalid"
                    info3 = "No valid depth pixels"
                    info4 = "XYZ: Invalid"
                    info5 = "Distance: Invalid"

                    text_color = (0, 0, 255)

                # 在 RGB 图像中标记 ROI 中心点
                cv2.circle(
                    color_display,
                    (center_u, center_v),
                    5,
                    (0, 0, 255),
                    -1
                )

                # Depth 图像绘制相同区域和中心点
                cv2.rectangle(
                    depth_display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    depth_display,
                    (center_u, center_v),
                    5,
                    (0, 0, 255),
                    -1
                )

                # RGB 窗口显示测量信息
                cv2.putText(
                    color_display,
                    info1,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    color_display,
                    info2,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    color_display,
                    info3,
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    color_display,
                    info4,
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    color_display,
                    info5,
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                # Depth 窗口显示测量信息
                cv2.putText(
                    depth_display,
                    info1,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    depth_display,
                    info2,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    depth_display,
                    info3,
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    depth_display,
                    info4,
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

                cv2.putText(
                    depth_display,
                    info5,
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2
                )

            # 显示图像
            cv2.imshow("Astra 2 - RGB", color_display)
            cv2.imshow("Astra 2 - Depth", depth_display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    # 关闭相机
    def stop(self):

        self.pipeline.stop()
        cv2.destroyAllWindows()

        print("\nAstra 2 相机已关闭！")


def main():

    camera = None

    try:
        camera = OrbbecCamera()
        camera.run()

    except KeyboardInterrupt:
        pass

    finally:
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()

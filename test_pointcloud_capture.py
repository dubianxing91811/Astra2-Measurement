import time

from camera.orbbec_camera import OrbbecCamera
from pointcloud.pointcloud_generator import PointCloudGenerator
from pointcloud.pointcloud_io import (
    create_pointcloud_directory,
    create_timestamped_ply_path,
    load_ply,
    get_pointcloud_statistics,
)


def main():
    camera = None

    try:
        print("========== 启动 Astra 2 ==========")
        camera = OrbbecCamera()

        generator = PointCloudGenerator()

        print("\n========== 等待相机稳定 ==========")

        result = None

        # 丢弃前几帧，等待 RGB-D 数据稳定
        for index in range(10):
            color, depth, scale, frameset = camera.get_frames(
                return_frameset=True
            )

            if frameset is None:
                print(f"第 {index + 1} 帧未获取到完整数据")
                continue

            if index < 5:
                continue

            result = generator.generate(frameset)

            if result is not None:
                print(f"成功生成点云，第 {index + 1} 帧")
                break

            time.sleep(0.05)

        if result is None:
            raise RuntimeError("连续采集后仍未生成有效点云")

        print("\n========== 点云数据 ==========")
        print("点数量：", len(result["xyz"]))
        print("颜色数量：", len(result["rgb"]))

        directory = create_pointcloud_directory()
        ply_path = create_timestamped_ply_path(directory)

        print("\n========== 保存 PLY ==========")
        generator.save(ply_path, result)
        print("保存路径：", ply_path)

        print("\n========== 使用 Open3D 回读验证 ==========")
        pcd = load_ply(ply_path)
        stats = get_pointcloud_statistics(pcd)

        for key, value in stats.items():
            print(f"{key}: {value}")

        print("\n点云测试完成！")

    except KeyboardInterrupt:
        print("\n用户中断测试")

    finally:
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()

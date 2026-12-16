from datetime import datetime
from pathlib import Path

import open3d as o3d
import numpy as np


def create_pointcloud_directory(project_root=None):
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent

    directory = Path(project_root) / "data" / "pointcloud"
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def create_timestamped_ply_path(directory, prefix="astra2"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return Path(directory) / f"{prefix}_{timestamp}.ply"


def load_ply(path):
    pcd = o3d.io.read_point_cloud(str(path))

    if pcd.is_empty():
        raise RuntimeError(f"PLY 文件为空或读取失败：{path}")

    return pcd


def get_pointcloud_statistics(pcd):
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    if len(points) == 0:
        raise ValueError("点云没有有效顶点")

    finite_mask = np.isfinite(points).all(axis=1)
    valid_points = points[finite_mask]

    if len(valid_points) == 0:
        raise ValueError("点云中没有有限坐标")

    return {
        "total_points": len(points),
        "finite_points": len(valid_points),
        "colored_points": len(colors),
        "x_range": (
            float(valid_points[:, 0].min()),
            float(valid_points[:, 0].max()),
        ),
        "y_range": (
            float(valid_points[:, 1].min()),
            float(valid_points[:, 1].max()),
        ),
        "z_range": (
            float(valid_points[:, 2].min()),
            float(valid_points[:, 2].max()),
        ),
    }

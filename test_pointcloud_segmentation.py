import open3d as o3d
import numpy as np

# ==============================
# 1. 读取点云
# ==============================

path = "data/pointcloud/astra2_20261216_052127_242108.ply"
pcd = o3d.io.read_point_cloud(path)

print("原始点云数量：", len(pcd.points))

pcd = pcd.remove_non_finite_points()
pcd = pcd.voxel_down_sample(voxel_size=5.0)

print("降采样后点数：", len(pcd.points))


# ==============================
# 2. DBSCAN 聚类
# ==============================

labels = np.array(
    pcd.cluster_dbscan(
        eps=15.0,
        min_points=30,
        print_progress=True
    )
)

max_label = labels.max()

print("\n检测到的聚类数量：", max_label + 1)


# ==============================
# 3. 聚类统计与颜色分配
# ==============================

rng = np.random.default_rng(42)

colors = np.zeros((len(labels), 3))
colors[labels < 0] = [0.3, 0.3, 0.3]

points = np.asarray(pcd.points)

print("\n========== 聚类详细信息 ==========")

for i in range(max_label + 1):

    mask = labels == i
    cluster_points = points[mask]

    color = rng.random(3)
    colors[mask] = color

    minimum = cluster_points.min(axis=0)
    maximum = cluster_points.max(axis=0)
    center = cluster_points.mean(axis=0)

    print(f"\n聚类 {i}")
    print("点数：", len(cluster_points))
    print("显示颜色 RGB：", np.round(color, 3))
    print("中心坐标 XYZ：", np.round(center, 2))

    print("X 范围：", round(maximum[0] - minimum[0], 2), "mm")
    print("Y 范围：", round(maximum[1] - minimum[1], 2), "mm")
    print("Z 范围：", round(maximum[2] - minimum[2], 2), "mm")


# ==============================
# 4. 显示聚类结果
# ==============================

# ==============================
# 4. 单独提取目标物体：聚类 8
# ==============================

target_id = 6

target_mask = labels == target_id
target_points = points[target_mask]

target_pcd = o3d.geometry.PointCloud()
target_pcd.points = o3d.utility.Vector3dVector(target_points)

# 保留原始 RGB 颜色
target_colors = np.asarray(pcd.colors)[target_mask]
target_pcd.colors = o3d.utility.Vector3dVector(target_colors)

print("\n========== 目标物体提取结果 ==========")
print("目标聚类编号：", target_id)
print("目标点数：", len(target_points))

minimum = target_points.min(axis=0)
maximum = target_points.max(axis=0)

print("X 尺寸：", round(maximum[0] - minimum[0], 2), "mm")
print("Y 尺寸：", round(maximum[1] - minimum[1], 2), "mm")
print("Z 尺寸：", round(maximum[2] - minimum[2], 2), "mm")

# 保存新物体提取结果
o3d.io.write_point_cloud(
    "data/pointcloud/object3_cluster.ply",
    target_pcd
)

print("已保存：data/pointcloud/object3_cluster.ply")

# 单独显示目标物体
o3d.visualization.draw_geometries(
    [target_pcd],
    window_name="Target Object - Cluster 8",
    width=1280,
    height=800
)

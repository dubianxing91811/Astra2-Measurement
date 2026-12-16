
import open3d as o3d
import numpy as np

# ==============================
# 1. 读取已经提取的目标点云
# ==============================

path = "data/pointcloud/object3_cluster.ply"
pcd = o3d.io.read_point_cloud(path)

print("原始目标点数：", len(pcd.points))

# ==============================
# 2. 统计离群点过滤
# ==============================

clean_pcd, inlier_indices = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

print("过滤后点数：", len(clean_pcd.points))
print("去除点数：", len(pcd.points) - len(clean_pcd.points))

# ==============================
# 3. PCA 定向包围盒
# ==============================

obb = clean_pcd.get_oriented_bounding_box()
obb.color = (1, 0, 0)

dimensions = np.asarray(obb.extent)
sorted_dimensions = np.sort(dimensions)[::-1]


print("\n========== PCA 定向尺寸 ==========")
print("三个方向尺寸：", np.round(dimensions, 2), "mm")
print("长：", round(sorted_dimensions[0], 2), "mm")
print("宽：", round(sorted_dimensions[1], 2), "mm")
print("厚：", round(sorted_dimensions[2], 2), "mm")

print("\n========== 定向包围盒中心 ==========")
print(np.round(obb.center, 2), "mm")

# ==============================
# 4. 显示过滤后的点云和包围盒
# ==============================

coordinate = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=50,
    origin=[0, 0, 0]
)

o3d.visualization.draw_geometries(
    [clean_pcd, obb, coordinate],
    window_name="Target Dimension Measurement",
    width=1280,
    height=800
)

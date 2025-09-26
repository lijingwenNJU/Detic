import cv2
import shutil
import numpy as np
import os
from plyfile import PlyData, PlyElement
#import open3d as o3d
from sklearn.decomposition import PCA
import trimesh
from sklearn.cluster import DBSCAN
from PIL import Image
from trimesh.creation import cylinder


def random_sampling(pc, num_sample, replace=None, return_choices=False):
    """Input is NxC, output is num_samplexC"""
    if replace is None:
        replace = pc.shape[0] < num_sample
    choices = np.random.choice(pc.shape[0], num_sample, replace=replace)
    if return_choices:
        return pc[choices], choices
    else:
        return pc[choices]

name="/disk/deepdata/workspace/zxh_workspace/dataset/ScanNet_processed/scannet_frames_25k_train/scene0000_00_000000_pc.npy"
#"/disk/deepdata/workspace/zxh_workspace/dataset/make_data_scannet200_cluster/scannet_frames_25k_200cls_train/scene0000_00_0_pc.npy"
#
pc_filename = "/disk/deepdata/workspace/zxh_workspace/dataset/scannet_25k_output_OV3det3/OV/1.ply"
#
mesh_vertices=np.load(name)
point_cloud = mesh_vertices[:, 0:6]
xyzrgb =  point_cloud
xyzrgb = random_sampling(xyzrgb, 50000)

np.save(pc_filename, xyzrgb)
np.savetxt("%s.txt"%(pc_filename), xyzrgb, fmt="%.3f")

# 新增代码：保存为 .ply
pc_ply_filename = pc_filename
point_cloud = trimesh.PointCloud(xyzrgb[:, :3])  # 只取 XYZ (前3列)
if xyzrgb.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
    point_cloud.colors = xyzrgb[:, 3:6] / 255.0  # 颜色归一化到 [0,1]
point_cloud.export(pc_ply_filename)  # 导出为 PLY

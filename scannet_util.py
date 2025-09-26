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

type2class_semseg = {
    "toilet": 0,
    "bed": 1,
    "chair": 2,
    "sofa": 3,
    "dresser": 4,
    "table": 5,
    "cabinet": 6,
    "bookshelf": 7,
    "pillow": 8,
    "sink": 9,
    "bathtub": 10,
    "refridgerator": 11,
    "desk": 12,
    "night stand": 13,
    "counter": 14,
    "door":15,
    "curtain": 16,
    "box": 17,
    "lamp": 18,
    "bag": 19
}
class2type_semseg = {
    type2class_semseg[t]: t for t in type2class_semseg
}

def generate_distinct_colors(num_colors):
    """Generate visually distinct colors for up to 67 classes"""
    # Using HSL color space to generate distinct colors
    colors = []
    for i in range(num_colors):
        hue = i * (360 / num_colors)
        saturation = 90 + (i % 10)  # Vary saturation slightly
        lightness = 50 + (i % 7)    # Vary lightness slightly
        # Convert HSL to RGB (simplified)
        h = hue / 60
        c = (100 - abs(2*lightness - 100)) * saturation / 10000
        x = c * (1 - abs(h % 2 - 1))
        
        if h < 1: r, g, b = c, x, 0
        elif h < 2: r, g, b = x, c, 0
        elif h < 3: r, g, b = 0, c, x
        elif h < 4: r, g, b = 0, x, c
        elif h < 5: r, g, b = x, 0, c
        else: r, g, b = c, 0, x
        
        m = lightness/100 - 0.5*c
        r, g, b = (r+m)*255, (g+m)*255, (b+m)*255
        colors.append([r, g, b])
    return np.clip(colors, 0, 255).astype(np.uint8)

# Pre-generate 67 distinct colors
CLASS_COLORS = generate_distinct_colors(67)

def write_oriented_bbox(scene_bbox, out_filename):
    """Export oriented (around Z axis) scene bbox to meshes
    Args:
        scene_bbox: (N x 7 numpy array): xyz pos of center and 3 lengths (dx,dy,dz)
            and heading angle around Z axis.
            Y forward, X right, Z upward. heading angle of positive X is 0,
            heading angle of positive Y is 90 degrees.
        out_filename: (string) filename
    """
    def heading2rotmat(heading_angle):
        pass
        rotmat = np.zeros((3,3))
        rotmat[2,2] = 1
        cosval = np.cos(heading_angle)
        sinval = np.sin(heading_angle)
        rotmat[0:2,0:2] = np.array([[cosval, -sinval],[sinval, cosval]])
        return rotmat

    def convert_oriented_box_to_trimesh_fmt(box):
        ctr = box[:3]
        lengths = box[3:6]
        trns = np.eye(4)
        trns[0:3, 3] = ctr
        trns[3,3] = 1.0            
        trns[0:3,0:3] = heading2rotmat(box[6])
        box_trimesh_fmt = trimesh.creation.box(lengths, trns)
        return box_trimesh_fmt

    scene = trimesh.scene.Scene()
    for box in scene_bbox:
        scene.add_geometry(convert_oriented_box_to_trimesh_fmt(box))        
    
    mesh_list = trimesh.util.concatenate(scene.dump())
    # save to ply file    
    trimesh.exchange.export.export_mesh(mesh_list, out_filename, file_type='ply')
    
    return

def write_oriented_bbox_wireframe(args, scene_bbox, out_filename):
    """Export oriented scene bbox wireframe to meshes with optional class-based coloring
    
    Args:
        args: command line arguments with out_bbox_with_color flag
        scene_bbox: (N x 8 numpy array): 
            xyz pos of center, 3 lengths (dx,dy,dz), heading angle, and class id
        out_filename: (string) output filename
    """
    def heading2rotmat(heading_angle):
        rotmat = np.zeros((3,3))
        rotmat[2,2] = 1
        cosval = np.cos(heading_angle)
        sinval = np.sin(heading_angle)
        rotmat[0:2,0:2] = np.array([[cosval, -sinval],[sinval, cosval]])
        return rotmat

    def get_box_vertices(center, lengths, rotation):
        dx, dy, dz = lengths / 2.0
        vertices_local = np.array([
            [-dx, -dy, -dz], [ dx, -dy, -dz],
            [ dx,  dy, -dz], [-dx,  dy, -dz],
            [-dx, -dy,  dz], [ dx, -dy,  dz],
            [ dx,  dy,  dz], [-dx,  dy,  dz]
        ])
        return (rotation @ vertices_local.T).T + center

    def generate_distinct_colors(num_colors):
        """Generate visually distinct colors for all classes"""
        # Using HSV color space for better distinction
        colors = []
        for i in range(num_colors):
            hue = i * (360.0 / num_colors)
            saturation = 0.7 + 0.2 * (i % 3)
            value = 0.8 + 0.15 * (i % 2)
            
            # HSV to RGB conversion
            h_i = int(hue / 60) % 6
            f = hue / 60 - h_i
            p = value * (1 - saturation)
            q = value * (1 - f * saturation)
            t = value * (1 - (1 - f) * saturation)
            
            if h_i == 0: r, g, b = value, t, p
            elif h_i == 1: r, g, b = q, value, p
            elif h_i == 2: r, g, b = p, value, t
            elif h_i == 3: r, g, b = p, q, value
            elif h_i == 4: r, g, b = t, p, value
            else: r, g, b = value, p, q
            
            colors.append([int(r*255), int(g*255), int(b*255)])
        return np.array(colors, dtype=np.uint8)

    # Pre-generate colors for 67 classes
    CLASS_COLORS = generate_distinct_colors(67)

    # Create a list to hold all meshes
    meshes = []
    line_radius = 0.01  # Radius of the wireframe lines
    
    for box in scene_bbox:
        center = box[:3]
        lengths = box[3:6]
        heading = box[6]
        class_id = int(box[7])
        
        rotation = heading2rotmat(heading)
        vertices = get_box_vertices(center, lengths, rotation)
        
        # Define the 12 edges of the box
        edges = [
            [0,1],[1,2],[2,3],[3,0],  # Bottom
            [4,5],[5,6],[6,7],[7,4],  # Top
            [0,4],[1,5],[2,6],[3,7]   # Sides
        ]
        
        if args.out_bbox_with_color:
            color = CLASS_COLORS[class_id % 67]
            # Create colored cylinders for each edge
            for edge in edges:
                line_mesh = cylinder(
                    radius=line_radius,
                    segment=[vertices[edge[0]], vertices[edge[1]]],
                    color=color
                )
                meshes.append(line_mesh)
        else:
            # Create uncolored cylinders for each edge
            for edge in edges:
                line_mesh = cylinder(
                    radius=line_radius,
                    segment=[vertices[edge[0]], vertices[edge[1]]]
                )
                meshes.append(line_mesh)
    
    # Combine all meshes into a single mesh
    combined_mesh = trimesh.util.concatenate(meshes)
    
    # Export the combined mesh
    combined_mesh.export(out_filename)

def load_matrix_from_txt(path, shape=(4, 4)):
    with open(path) as f:
        txt = f.readlines()
    txt = ''.join(txt).replace('\n', ' ')
    matrix = [float(v) for v in txt.split()]
    return np.array(matrix).reshape(shape)

def heading2rotmat(heading_angle):
    rotmat = np.zeros((3,3))
    rotmat[2,2] = 1
    cosval = np.cos(heading_angle)
    sinval = np.sin(heading_angle)
    rotmat[0:2,0:2] = np.array([[cosval, -sinval],[sinval, cosval]])
    return rotmat

def convert_from_uvd(u, v, d, intr, pose):
    # u is width index, v is height index
    depth_scale = 1000
    z = d/depth_scale

    u = np.expand_dims(u, axis=0)
    v = np.expand_dims(v, axis=0)
    padding = np.ones_like(u)    
    uv = np.concatenate([u,v,padding], axis=0)
    xyz = (np.linalg.inv(intr[:3,:3]) @ uv) * np.expand_dims(z,axis=0)
    xyz_local = xyz.copy()   
    xyz = np.concatenate([xyz,padding], axis=0)
    xyz = pose @ xyz
    xyz[:3,:] /= xyz[3,:] 

    #np.savetxt("xyz.txt", xyz.T, fmt="%.3f")
    return xyz[:3, :].T, xyz_local.T

def convert_from_uvd_pred_depth(u, v, d, intr, pose):
    # u is width index, v is height index
    #depth_scale = 1000
    z = d #/depth_scale

    u = np.expand_dims(u, axis=0)
    v = np.expand_dims(v, axis=0)
    padding = np.ones_like(u)
    
    uv = np.concatenate([u,v,padding], axis=0)
    xyz = (np.linalg.inv(intr[:3,:3]) @ uv) * np.expand_dims(z,axis=0)
    xyz_local = xyz.copy()
    
    xyz = np.concatenate([xyz,padding], axis=0)

    xyz = pose @ xyz
    xyz[:3,:] /= xyz[3,:] 

    #np.savetxt("xyz.txt", xyz.T, fmt="%.3f")
    return xyz[:3, :].T, xyz_local.T

def get_color_label(xyz, intrinsic_image, rgb, mask):
    #import pdb;pdb.set_trace()
    mask = mask.transpose(1,2,0) #(15, 968, 1296)->(968, 1296, 15)
    
    height, width, ins_num = mask.shape
    intrinsic_image = intrinsic_image[:3,:3]

    xyz_uniform = xyz/xyz[:,2:3]
    xyz_uniform = xyz_uniform.T

    uv = intrinsic_image @ xyz_uniform

    uv /= uv[2:3, :]
    uv = np.around(uv).astype(int)
    uv = uv.T

    uv[:, 0] = np.clip(uv[:, 0], 0, width-1)
    uv[:, 1] = np.clip(uv[:, 1], 0, height-1)

    uv_ind = uv[:, 1]*width + uv[:, 0]
        
    pc_rgb = np.take_along_axis(rgb.reshape([-1,3]), np.expand_dims(uv_ind, axis=1), axis=0)
    pc_ins = np.take_along_axis(mask.reshape([-1,ins_num]), np.expand_dims(uv_ind, axis=1), axis=0).astype(int)
    return pc_rgb, pc_ins

def write_ply(save_path,points,text=True):
    points = [tuple(x) for x in points.tolist()]
    vertex = np.array(points, dtype=[('x', 'f4'), ('y', 'f4'),('z', 'f4'),('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    el = PlyElement.describe(vertex, 'vertex', comments=['vertices'])
    PlyData([el], text=text).write(save_path)

def compute_bbox(in_pc):
    pca = PCA(2)
    pca.fit(in_pc[:,:2])
    yaw_vec = pca.components_[0,:]
    yaw = np.arctan2(yaw_vec[1],yaw_vec[0])

    in_pc_tmp = in_pc.copy()
    in_pc_tmp = heading2rotmat(-yaw) @ in_pc_tmp[:,:3].T

    x_min = in_pc_tmp[0,:].min()
    x_max = in_pc_tmp[0,:].max()
    y_min = in_pc_tmp[1,:].min()
    y_max = in_pc_tmp[1,:].max()
    z_min = in_pc_tmp[2,:].min()
    z_max = in_pc_tmp[2,:].max()

    dx = x_max-x_min
    dy = y_max-y_min
    dz = z_max-z_min

    bbox = heading2rotmat(yaw) @ np.array([[x_min,y_min,z_min],[x_max,y_max,z_max]]).T
    bbox = bbox.T
    x_min,y_min,z_min = bbox[0]
    x_max,y_max,z_max = bbox[1]

    cx = (x_min+x_max)/2
    cy = (y_min+y_max)/2
    cz = (z_min+z_max)/2

    rst_bbox = np.expand_dims(np.array([cx, cy, cz, dx/2, dy/2, dz/2, -1*yaw]), axis=0)
    #print(rst_bbox.shape)


    #write_oriented_bbox(rst_bbox, "rst.ply")
    #write_ply(in_pc[:,:3], "pc.ply")
    #print(cx, cy, cz, dx, dy, dz, yaw)
    #exit()
    return rst_bbox

def get_split_point(labels):
    index = np.argsort(labels)
    label = labels[index]
    label_shift = label.copy()
    
    label_shift[1:] = label[:-1]
    remain = label - label_shift
    step_index = np.where(remain > 0)[0].tolist()
    step_index.insert(0,0)
    step_index.append(labels.shape[0])
    return step_index,index

def GridSample3D(in_pc, voxel_size):
    in_pc_ = in_pc[:,:3].copy()
    quantized_pc = np.around(in_pc_ / voxel_size)
    quantized_pc -= np.min(quantized_pc, axis=0)
    pc_boundary = np.max(quantized_pc, axis=0) - np.min(quantized_pc, axis=0)
    
    voxel_index = quantized_pc[:,0] * pc_boundary[1] * pc_boundary[2] + quantized_pc[:,1] * pc_boundary[2] + quantized_pc[:,2]
    
    split_point, index = get_split_point(voxel_index)
    
    in_pc = in_pc[index,:]
    out_pc = in_pc[split_point[:-1],:]
        
    #remap index in_pc to out_pc
    remap = np.zeros(in_pc.shape[0])
        
    for ind in range(len(split_point)-1):
        cur_start = split_point[ind]
        cur_end = split_point[ind+1]
        remap[cur_start:cur_end] = ind
    
    remap_back = remap.copy()
    remap_back[index] = remap
    
    remap_back = remap_back.astype(int64)
    return out_pc, remap_back

def random_sampling(pc, num_sample, replace=None, return_choices=False):
    """Input is NxC, output is num_samplexC"""
    if replace is None:
        replace = pc.shape[0] < num_sample
    choices = np.random.choice(pc.shape[0], num_sample, replace=replace)
    if return_choices:
        return pc[choices], choices
    else:
        return pc[choices]

def downsample_pc(pc):
    rst_pc, _ = GridSample3D(pc, 0.013)

    if rst_pc.shape[0] < 20000:
        rst_pc = random_sampling(pc, 30000)

    if rst_pc.shape[0] > 100000:
        rst_pc = random_sampling(rst_pc, 100000)

    return rst_pc

def rgb2pc(pose, intrinsic_image, rgb_path, depth_path):
    cam_pose = pose  # 世界坐标系到相机坐标系的变换矩阵
    cam_intrin = intrinsic_image   # 相机内参
    # 读取 RGB 图像并调整尺寸
    this_img = cv2.imread(rgb_path).astype(np.float32)
    this_H, this_W, _ = this_img.shape
    new_H, new_W = 480, 640
    new_img = cv2.resize(this_img, (new_W, new_H))

    # 调整相机内参
    W_factor = new_W / this_W
    H_factor = new_H / this_H
    cam_intrin[0, 0] *= W_factor  # 调整 fx
    cam_intrin[0, 2] *= W_factor  # 调整 cx
    cam_intrin[1, 1] *= H_factor  # 调整 fy
    cam_intrin[1, 2] *= H_factor  # 调整 cy

    # 读取深度图像并转换为米
    depth_gt = Image.open(depth_path).convert('I;16')
    depth_gt = np.array(depth_gt) / 1000.0

    # 获取相机内参
    fx = cam_intrin[0, 0]
    fy = cam_intrin[1, 1]
    cx = cam_intrin[0, 2]
    cy = cam_intrin[1, 2]

    # 生成像素坐标网格
    u, v = np.meshgrid(np.arange(new_W), np.arange(new_H))
    u = u.flatten()
    v = v.flatten()

    # 获取深度值
    d = depth_gt.flatten()

    # 过滤无效深度值（深度值为 0.1 表示无效点）
    valid_mask = d > 0.1
    u = u[valid_mask]
    v = v[valid_mask]
    d = d[valid_mask]

    # 计算相机坐标系下的 3D 点
    Z = d
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    points_cam = np.stack((X, Y, Z), axis=-1)  # (N, 3)

    # 将相机坐标系下的点转换到世界坐标系
    homogeneous_points = np.concatenate((points_cam, np.ones((points_cam.shape[0], 1))), axis=-1)  # (N, 4)
    points_world = (cam_pose @ homogeneous_points.T).T  # (N, 4)
    points_world = points_world[:, :3]  # 去掉齐次坐标

    # 提取 RGB 颜色（BGR -> RGB）
    rgb_values = new_img[v, u]  # (N, 3) [BGR]
    rgb_values = rgb_values[:, ::-1].astype(np.uint8)  # 转换为 RGB 并确保类型为 uint8

    return points_world, rgb_values



def generate_contour_mask(segs, bg_mask, height, width):
    """
    生成轮廓遮罩：
    - segs: List[np.ndarray], 每个元素是 (height, width) 的 bool 数组
    - bg_mask: (height, width) bool 数组，背景区域为 True
    - 返回: (height, width) bool 数组，轮廓=False，非轮廓=True
    """
    target_w = width
    target_h = height
    semantic_mask = segs
    contour_mask = bg_mask.astype(np.uint8)
    for i in range(semantic_mask.shape[0]):
        # 1. 获取当前实例的 mask（968x1296，True/False）
        instance_mask = semantic_mask[i]

        # 2. 缩小为 480x640（使用 INTER_NEAREST 保持二值性）
        resized_mask = cv2.resize(
            instance_mask.astype(np.uint8) * 255,  # 转为 uint8 [0, 255]
            (target_w, target_h),                  # 注意 OpenCV 是 (width, height)
            interpolation=cv2.INTER_NEAREST        # 最近邻插值（避免模糊）
        )
        resized_mask = resized_mask > 0            # 转回 bool

        # 3. 提取轮廓（RETR_EXTERNAL 只检测最外层）
        contours, _ = cv2.findContours(
            resized_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        #import pdb;pdb.set_trace()
        # 4. 在 combined_boundaries 上绘制轮廓（轮廓位置设为 False）
        cv2.drawContours(
            image=contour_mask,  # 转为 uint8 供 OpenCV 使用
            contours=contours,
            contourIdx=-1,  # 绘制所有轮廓
            color=0,        # 绘制为 0（False）
            thickness=5,    # 单像素宽边界
            lineType=cv2.LINE_8,
        )
    #import pdb;pdb.set_trace()
    # --- 添加图像边框（最外一圈像素）为轮廓 ---
    # contour_mask[0, :] = False      # 上边框
    # contour_mask[-1, :] = False     # 下边框
    # contour_mask[:, 0] = False      # 左边框
    # contour_mask[:, -1] = False     # 右边框

    cv2.rectangle(contour_mask,pt1=(0,0),pt2=(target_w-1,target_h-1),color=0,thickness=5)

    # 确保输出为 bool 类型
    contour_mask = contour_mask.astype(bool) #480 640

    return contour_mask

def make_pseudo_label_w_depth_gt(input_dir, out_dir, classes, masks, img_path):
    #import pdb;pdb.set_trace()
    bbox_num = classes.shape[0]
    scene_name = img_path.split("/")[-3]
    img_index = img_path.split("/")[-1].split(".")[0]
    
    # change path
    scannet_base_path = input_dir # Replace it with the path to scannet_frames_25k
    tgt_path = out_dir # Replace it with the path to output path,(e.g. ./scannet_frames_25k_20cls_train)
    scene_path = os.path.join(scannet_base_path,scene_name)
    intrinsic_depth = load_matrix_from_txt(os.path.join(scene_path, 'intrinsics_depth.txt'))
    intrinsic_image = load_matrix_from_txt(os.path.join(scene_path, 'intrinsics_color.txt'))

    intrinsic_image_filename = os.path.join(tgt_path, "%s_image_intrinsic.txt"%(scene_name))
    intrinsic_depth_filename = os.path.join(tgt_path, "%s_depth_intrinsic.txt"%(scene_name))

    if not os.path.exists(intrinsic_image_filename):
        shutil.copy(os.path.join(scene_path, 'intrinsics_color.txt'), intrinsic_image_filename)        
    if not os.path.exists(intrinsic_depth_filename):
        shutil.copy(os.path.join(scene_path, 'intrinsics_depth.txt'), intrinsic_depth_filename)

    cam_pose = load_matrix_from_txt(os.path.join(scene_path, "./pose", '%s.txt'%(img_index)))
    pose = cam_pose.copy()
    # pose[:3,3] -= pose[:3,3]
    # pose_filename = os.path.join(tgt_path,"%s_%s_pose.txt"%(scene_name,img_index))
    # np.savetxt(pose_filename, pose, fmt="%.5f")

    color_map = cv2.imread(os.path.join(scene_path,"./color",'%s.jpg'%(img_index)))
    color_map = cv2.cvtColor(color_map,cv2.COLOR_BGR2RGB)
    depth_map = cv2.imread(os.path.join(scene_path,"./depth",'%s.png'%(img_index)),-1)
    #print(depth_map.shape)

    # convert depth map to point cloud
    height, width = depth_map.shape    
    w_ind = np.arange(width)
    h_ind = np.arange(height)

    ww_ind, hh_ind = np.meshgrid(w_ind, h_ind)
    ww_ind = ww_ind.reshape(-1)
    hh_ind = hh_ind.reshape(-1)
    depth_map = depth_map.reshape(-1)

    valid = np.where(depth_map > 0.1)[0]
    ww_ind = ww_ind[valid]
    hh_ind = hh_ind[valid]
    depth_map = depth_map[valid]
    
    xyz, xyz_local = convert_from_uvd(ww_ind, hh_ind, depth_map, intrinsic_depth, pose)
    xyz_offset = np.mean(xyz, axis=0) #array([2.14569523, 1.31078155, 0.62799583])
    xyz -= xyz_offset
    pose[:3,3] -= xyz_offset
    #import pdb;pdb.set_trace()
    #array([[-9.55421e-01,  1.19616e-01, -2.69932e-01,  2.65583e+00],
    #   [ 2.95248e-01,  3.88339e-01, -8.72939e-01,  2.98160e+00],
    #   [ 4.07581e-04, -9.13720e-01, -4.06343e-01,  1.36865e+00],
    #   [ 0.00000e+00,  0.00000e+00,  0.00000e+00,  1.00000e+00]])
    
    # #array([[-9.55421000e-01,  1.19616000e-01, -2.69932000e-01,
    #      5.10134770e-01],
    #    [ 2.95248000e-01,  3.88339000e-01, -8.72939000e-01,
    #      1.67081845e+00],
    #    [ 4.07581000e-04, -9.13720000e-01, -4.06343000e-01,
    #      7.40654173e-01],
    #    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
    #      1.00000000e+00]])
    
       
    rgb, ins = get_color_label(xyz_local, intrinsic_image, color_map, masks) #
    # (Pdb) rgb.shape
    # (276497, 3)
    # (Pdb) ins.shape
    # (276497, 15)

    all_bbox = []
    valid_ins = []
    for mask_ind in range(ins.shape[1]):
        cur_mask = ins[:,mask_ind]
        cur_valid = np.where(cur_mask>0)[0]
        cur_ins_pc = xyz[cur_valid, :].copy() #0的shape是(29347, 3)
        step_interval = max((1, int(cur_ins_pc.shape[0]/3000)))
        cur_ins_pc = cur_ins_pc[0:cur_ins_pc.shape[0]:step_interval, :]
        
        if cur_ins_pc.shape[0] < 100:
            continue

        db = DBSCAN(eps=0.3, min_samples=100).fit(cur_ins_pc) #聚类

        cur_ins_pc_remove_outiler = []
        for cluster in np.unique(db.labels_):
            if cluster < 0:
                continue

            cluster_ind = np.where(db.labels_==cluster)[0]
            if cluster_ind.shape[0] / cur_ins_pc.shape[0] < 0.1 or cluster_ind.shape[0] <= 100:
                continue

            cur_ins_pc_remove_outiler.append(cur_ins_pc[cluster_ind,:])


        if len(cur_ins_pc_remove_outiler) < 1:
            continue

        valid_ins.append(mask_ind)
        cur_ins_pc = np.concatenate(cur_ins_pc_remove_outiler, axis=0)

        cur_bbox = compute_bbox(cur_ins_pc)
        all_bbox.append(cur_bbox)
        #np.savetxt("debug_pc_%03d.txt"%(mask_ind), cur_ins_pc, fmt="%.3f")


    if len(all_bbox)<1:
        return

    all_bbox = np.concatenate(all_bbox, axis=0)
    all_bbox = np.concatenate([all_bbox, np.expand_dims(classes[valid_ins], axis=1)], axis=1)

    pseudo_label_filename = os.path.join(tgt_path,"%s_%s_bbox"%(scene_name,img_index))
    np.save(pseudo_label_filename, all_bbox)

    all_bbox[:,3:6] *= 2
    all_bbox[:,6] *= -1
    write_oriented_bbox(all_bbox[:,:7], "%s.ply"%(pseudo_label_filename))

    pc_filename = os.path.join(tgt_path,"%s_%s_pc"%(scene_name,img_index))

    xyzrgb = np.concatenate([xyz, rgb], axis=1)
    xyzrgb = random_sampling(xyzrgb, 50000)

    np.save(pc_filename, xyzrgb)
    np.savetxt("%s.txt"%(pc_filename), xyzrgb, fmt="%.3f")
    
    # 新增代码：保存为 .ply
    pc_ply_filename = os.path.join(tgt_path, "%s_%s_pc_gt.ply" % (scene_name, img_index))
    point_cloud = trimesh.PointCloud(xyzrgb[:, :3])  # 只取 XYZ (前3列)
    if xyzrgb.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
        point_cloud.colors = xyzrgb[:, 3:6] / 255.0  # 颜色归一化到 [0,1]
    point_cloud.export(pc_ply_filename)  # 导出为 PLY

    pose_filename = os.path.join(tgt_path,"%s_%s_pose.txt"%(scene_name,img_index))
    np.savetxt(pose_filename, pose, fmt="%.5f")
    # exit()
    #"""#############################################################Ov3det
    rgb_path = os.path.join(scene_path,"./color",'%s.jpg'%(img_index))
    depth_path = os.path.join(scene_path,"./depth",'%s.png'%(img_index))
    pcs, rgb_values= rgb2pc(pose, intrinsic_image.copy(), rgb_path, depth_path) 

    xyzrgb1 = np.concatenate([pcs, rgb_values], axis=1)
    xyzrgb1 = random_sampling(xyzrgb1, 50000)
    
    pc_ply_filename = os.path.join(tgt_path, "%s_%s_Ov3det_pose0.ply" % (scene_name, img_index))
    point_cloud = trimesh.PointCloud(xyzrgb1[:, :3])  # 只取 XYZ (前3列)
    if xyzrgb1.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
        point_cloud.colors = xyzrgb1[:, 3:6] / 255.0  # 颜色归一化到 [0,1]
    point_cloud.export(pc_ply_filename)  # 导出为 PLY
    #"""
    ###########################################################################Coda:
    #这种是原始pose，没有去掉点云的xyz的平均值。位置和大小都不一样。 Coda和OVdet的大小一样，但位置和这个原始pose一样。
    # 经查证，问题在array的变量改变了，前面的变动导致后面的变化了，所以Coda是直接投影pose和xyz, OVdet是去掉xyz_mean的pose和xyz.
    rgb_path = os.path.join(scene_path,"./color",'%s.jpg'%(img_index))
    depth_path = os.path.join(scene_path,"./depth",'%s.png'%(img_index))
    pcs, rgb_values= rgb2pc(cam_pose, intrinsic_image.copy(), rgb_path, depth_path)
    xyzrgb1 = np.concatenate([pcs, rgb_values], axis=1)
    xyzrgb1 = random_sampling(xyzrgb1, 50000)
    
    pc_ply_filename = os.path.join(tgt_path, "%s_%s_coda_pose1.ply" % (scene_name, img_index))
    point_cloud = trimesh.PointCloud(xyzrgb1[:, :3])  # 只取 XYZ (前3列)
    if xyzrgb1.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
        point_cloud.colors = xyzrgb1[:, 3:6] / 255.0  # 颜色归一化到 [0,1]
    point_cloud.export(pc_ply_filename)  # 导出为 PLY

    return


def make_pseudo_label_w_depth_map(args, input_dir, out_dir, classes, masks, img_path, depth_map):
    #import pdb;pdb.set_trace()
    bbox_num = classes.shape[0]
    scene_name = img_path.split("/")[-3]
    img_index = img_path.split("/")[-1].split(".")[0]
    
    # change path
    scannet_base_path = input_dir # Replace it with the path to scannet_frames_25k
    tgt_path = out_dir # Replace it with the path to output path,(e.g. ./scannet_frames_25k_20cls_train)
    scene_path = os.path.join(scannet_base_path, scene_name)
    intrinsic_depth = load_matrix_from_txt(os.path.join(scene_path, 'intrinsics_depth.txt'))
    intrinsic_image = load_matrix_from_txt(os.path.join(scene_path, 'intrinsics_color.txt'))

    intrinsic_image_filename = os.path.join(tgt_path, "%s_image_intrinsic.txt"%(scene_name))
    intrinsic_depth_filename = os.path.join(tgt_path, "%s_depth_intrinsic.txt"%(scene_name))

    if not os.path.exists(intrinsic_image_filename):
        shutil.copy(os.path.join(scene_path, 'intrinsics_color.txt'), intrinsic_image_filename)        
    if not os.path.exists(intrinsic_depth_filename):
        shutil.copy(os.path.join(scene_path, 'intrinsics_depth.txt'), intrinsic_depth_filename)

    pose = load_matrix_from_txt(os.path.join(scene_path, "./pose", '%s.txt'%(img_index)))
    # pose[:3,3] -= pose[:3,3]
    # pose_filename = os.path.join(tgt_path,"%s_%s_pose.txt"%(scene_name,img_index))
    # np.savetxt(pose_filename, pose, fmt="%.5f")

    color_map = cv2.imread(os.path.join(scene_path,"./color",'%s.jpg'%(img_index)))
    color_map = cv2.cvtColor(color_map,cv2.COLOR_BGR2RGB)

    #import pdb;pdb.set_trace()
    depth_gt = cv2.imread(os.path.join(scene_path,"./depth",'%s.png'%(img_index)),-1) #(480, 640)
    if not args.flag_depthanything_as_gt:
        depth_map = depth_gt #(480, 640)
    #import pdb;pdb.set_trace()
    #print(depth_map.shape)
    # convert depth map to point cloud

    #-----------------------对轮廓进行深度mask---------------------------
    height, width = depth_map.shape    #480 640 
    # 初始化全 True 的背景（480x640）
    bg_mask = np.ones((height, width), dtype=bool)
    if args.depth_map_mask: #是否对轮廓进行mask
        contour_mask = generate_contour_mask(masks, bg_mask, height, width)  #480 640
    else:
        contour_mask = bg_mask
    
    # 如果启用 floor_mask 且文件存在，加载并合并
    floor_mask = np.zeros((1, height, width), dtype=bool)  # (1, 968, 1296)
    if args.floor_mask_in_pc:
        floor_mask_path = os.path.join(scene_path, "floor_mask", f"{img_index}.npy")
        if os.path.exists(floor_mask_path):
            floor_masks_npy = np.load(floor_mask_path)  # (n, 968, 1296)
            floor_mask = np.any(floor_masks_npy.copy(), axis=0, keepdims=True)  # (1, 968, 1296)
    # 首先去除单维度，变成 (968, 1296)
    floor_mask = floor_mask.squeeze(0)
    # 使用最近邻插值保持二值性质
    floor_mask_resized = cv2.resize(floor_mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    # 转换回布尔类型
    floor_mask = floor_mask_resized.astype(bool)
    #import pdb;pdb.set_trace()

    
    
    w_ind = np.arange(width)
    h_ind = np.arange(height)

    ww_ind, hh_ind = np.meshgrid(w_ind, h_ind)
    ww_ind = ww_ind.reshape(-1)
    hh_ind = hh_ind.reshape(-1)
    depth_map = depth_map.reshape(-1)

    valid = (depth_map > 0.1) & contour_mask.reshape(-1) & ~floor_mask.reshape(-1)
    valid_indices = np.where(valid)[0] #(276497,)
    

    ww_ind = ww_ind[valid_indices] #array([  0,   1,   2, ..., 637, 638, 639])
    hh_ind = hh_ind[valid_indices] #array([  0,   0,   0, ..., 479, 479, 479])

    #(Pdb) depth_map.shape
    # (307200,)
    # (Pdb) valid.shape
    # (276497,)

    depth_map = depth_map[valid_indices]
    #import pdb;pdb.set_trace()
    if args.flag_depthanything_as_gt:
        xyz, xyz_local = convert_from_uvd_pred_depth(ww_ind, hh_ind, depth_map, intrinsic_depth, pose)
    else:
        xyz, xyz_local = convert_from_uvd(ww_ind, hh_ind, depth_map, intrinsic_depth, pose)
    if args.form == "OV3det":
        ######如果要生成OV3det这样的，取消下面三列的注释
        xyz_offset = np.mean(xyz, axis=0)
        xyz -= xyz_offset
        pose[:3,3] -= xyz_offset
    #import pdb;pdb.set_trace()
    #color_map: (968, 1296, 3)

    #----------------------对seg进行腐蚀&floor_mask-------------------------------
    # 初始化 floor_mask（全 True，如果不需要 floor_mask 或路径不存在）
    # 初始化 floor_mask（全 True，表示默认不遮挡任何区域）
    ori_h, ori_w, _ = color_map.shape
    floor_mask = np.zeros((1, ori_h, ori_w), dtype=bool)  # (1, 968, 1296)

    # 如果启用 floor_mask 且文件存在，加载并合并
    if args.floor_mask_in_ins:
        floor_mask_path = os.path.join(scene_path, "floor_mask", f"{img_index}.npy")
        if os.path.exists(floor_mask_path):
            floor_masks_npy = np.load(floor_mask_path)  # (n, 968, 1296)
            floor_mask = np.any(floor_masks_npy.copy(), axis=0, keepdims=True)  # (1, 968, 1296) #floor的地方是True

        
    # 定义侵蚀核（kernel）
    kernel = np.ones((3, 3), dtype=np.uint8)  # 3x3 方形核，可调整大小
    # 存储侵蚀后的 masks
    #eroded_masks = []

    # if args.seg_map_mask: #是否对每个实例进行标签腐蚀
    #     for i in range(masks.shape[0]):
    #         # 转为 uint8 (0 或 255)
    #         mask_uint8 = np.uint8(masks[i] * 255)

    #         # 侵蚀操作（前景 True 会缩小）
    #         eroded = cv2.erode(mask_uint8, kernel, iterations=1)

    #         # 转回 bool 并存储
    #         eroded_masks.append(eroded > 0)

    #     eroded_masks = np.array(eroded_masks)  # (6, 968, 1296) bool
    #     masks = eroded_masks

    # 处理 masks
    processed_masks = []
    for i in range(masks.shape[0]):
        # 1. 先腐蚀（如果启用 seg_map_mask）
        mask_i = masks[i].copy()  # 避免修改原数据
        if args.seg_map_mask:
            mask_uint8 = np.uint8(mask_i * 255)
            eroded = cv2.erode(mask_uint8, kernel, iterations=1)
            mask_i = eroded > 0

        # 2. 再应用 floor_mask：floor_mask=True 的位置强制设为 False
        mask_i = mask_i & (~floor_mask.squeeze(0))  # squeeze 去掉第0维的1

        processed_masks.append(mask_i)

    processed_masks = np.array(processed_masks)  # 形状 (n, 968, 1296)


    rgb, ins = get_color_label(xyz_local, intrinsic_image, color_map, processed_masks) #
    # (Pdb) rgb.shape
    # (276497, 3)
    # (Pdb) ins.shape
    # (276497, 15)
    #----------------------------生成伪标签------------------------------------
    all_bbox = []
    valid_ins = []
    for mask_ind in range(ins.shape[1]):
        cur_mask = ins[:,mask_ind]
        cur_valid = np.where(cur_mask>0)[0]

        cur_ins_pc = xyz[cur_valid, :].copy() #0的shape是(29347, 3)

        step_interval = max((1, int(cur_ins_pc.shape[0]/3000)))
        cur_ins_pc = cur_ins_pc[0:cur_ins_pc.shape[0]:step_interval, :]
        
        if cur_ins_pc.shape[0] < 100:
            continue

        db = DBSCAN(eps=0.3, min_samples=100).fit(cur_ins_pc) #聚类

        cur_ins_pc_remove_outiler = []
        for cluster in np.unique(db.labels_):
            if cluster < 0:
                continue

            cluster_ind = np.where(db.labels_==cluster)[0]
            if cluster_ind.shape[0] / cur_ins_pc.shape[0] < 0.1 or cluster_ind.shape[0] <= 100:
                continue

            cur_ins_pc_remove_outiler.append(cur_ins_pc[cluster_ind,:])


        if len(cur_ins_pc_remove_outiler) < 1:
            continue

        valid_ins.append(mask_ind)
        cur_ins_pc = np.concatenate(cur_ins_pc_remove_outiler, axis=0)

        cur_bbox = compute_bbox(cur_ins_pc)
        all_bbox.append(cur_bbox)
        #np.savetxt("debug_pc_%03d.txt"%(mask_ind), cur_ins_pc, fmt="%.3f")

    #import pdb;pdb.set_trace()
    if len(all_bbox)<1:
        print("no bbox!")
        
        # 创建空的边界框数组 (0行, 8列)
        all_bbox = np.zeros((0, 8), dtype=np.float32)
        pseudo_label_filename = os.path.join(tgt_path,"%s_%s_bbox.npy"%(scene_name, img_index))
        np.save(pseudo_label_filename, all_bbox)
        return

    all_bbox = np.concatenate(all_bbox, axis=0)
    all_bbox = np.concatenate([all_bbox, np.expand_dims(classes[valid_ins], axis=1)], axis=1)

    pseudo_label_filename = os.path.join(tgt_path,"%s_%s_bbox"%(scene_name, img_index))
    np.save(pseudo_label_filename, all_bbox)

    all_bbox[:,3:6] *= 2
    all_bbox[:,6] *= -1
    

    if args.out_bbox_with_line:
        write_oriented_bbox_wireframe(args, all_bbox, "%s.ply"%(pseudo_label_filename))
    else:
        write_oriented_bbox(all_bbox[:,:7], "%s.ply"%(pseudo_label_filename))

    pc_filename = os.path.join(tgt_path,"%s_%s_pc"%(scene_name,img_index))
    

    xyzrgb = np.concatenate([xyz, rgb], axis=1)
    xyzrgb = random_sampling(xyzrgb, 50000)

    np.save(pc_filename, xyzrgb)
    np.savetxt("%s.txt"%(pc_filename), xyzrgb, fmt="%.3f")

    # 新增代码：保存为 .ply
    pc_ply_filename = os.path.join(tgt_path, "%s_%s_pc.ply" % (scene_name, img_index))
    point_cloud = trimesh.PointCloud(xyzrgb[:, :3])  # 只取 XYZ (前3列)
    if xyzrgb.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
        point_cloud.colors = xyzrgb[:, 3:6] / 255.0  # 颜色归一化到 [0,1]
    point_cloud.export(pc_ply_filename)  # 导出为 PLY

    pose_filename = os.path.join(tgt_path,"%s_%s_pose.txt"%(scene_name,img_index))
    np.savetxt(pose_filename, pose, fmt="%.5f")

    #----------保存轮廓线结果------------
    # 1. 读取原图并缩放到 480x640
    print_contour = 1
    if print_contour:
        #import pdb;pdb.set_trace()
        original_img = cv2.imread(os.path.join(scene_path,"./color",'%s.jpg'%(img_index))) # 替换为你的图片路径
        original_img = cv2.resize(original_img, (640, 480))  # OpenCV尺寸顺序 (width, height)

        #  对轮廓进行膨胀（加粗）
        kernel = np.ones((5, 5), dtype=np.uint8)  # 膨胀核大小（越大轮廓越粗）
        contour_dilated = cv2.dilate(
            (~contour_mask).astype(np.uint8),  # 取反，因为 dilate 操作的是白色区域
            kernel,
            iterations=1
        )
        contour_dilated = contour_dilated > 0  # 转回bool

        # 4. 创建红色半透明叠加层（膨胀后的轮廓）
        contour_overlay = np.zeros((480, 640, 3), dtype=np.uint8)  # 全黑背景
        contour_overlay[contour_dilated] = [0, 0, 255]  # 膨胀后的轮廓设为红色

        # 5. 将轮廓叠加到原图（半透明效果）
        alpha = 0.5  # 透明度
        output_img = cv2.addWeighted(original_img, 1, contour_overlay, alpha, 0)
        outlier_img_filename = os.path.join(tgt_path,"%s_%s_outlier.jpg"%(scene_name,img_index))
        # 可选：保存结果
        cv2.imwrite(outlier_img_filename, output_img)

    return

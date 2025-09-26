import numpy as np
import cv2
import os
import scipy.io as sio
from PIL import Image
# Mesh IO
import trimesh
from plyfile import PlyData, PlyElement
import matplotlib.pyplot as pyplot
from trimesh.creation import cylinder
        
class SUNObject3d(object):
    def __init__(self, line):
        data = line.split(' ')
        data[1:] = [float(x) for x in data[1:]]
        self.classname = data[0]
        self.xmin = data[1] 
        self.ymin = data[2]
        self.xmax = data[1]+data[3]
        self.ymax = data[2]+data[4]
        self.box2d = np.array([self.xmin,self.ymin,self.xmax,self.ymax])
        self.centroid = np.array([data[5],data[6],data[7]])
        self.unused_dimension = np.array([data[8],data[9],data[10]])
        self.w = data[8]
        self.l = data[9]
        self.h = data[10]
        self.orientation = np.zeros((3,))
        self.orientation[0] = data[11]
        self.orientation[1] = data[12]
        self.heading_angle = -1 * np.arctan2(self.orientation[1], self.orientation[0])

class SUNRGBD_Calibration(object):
    ''' Calibration matrices and utils
        We define five coordinate system in SUN RGBD dataset

        camera coodinate:
            Z is forward, Y is downward, X is rightward

        depth coordinate:
            Just change axis order and flip up-down axis from camera coord

        upright depth coordinate: tilted depth coordinate by Rtilt such that Z is gravity direction,
            Z is up-axis, Y is forward, X is right-ward

        upright camera coordinate:
            Just change axis order and flip up-down axis from upright depth coordinate

        image coordinate:
            ----> x-axis (u)
           |
           v
            y-axis (v) 

        depth points are stored in upright depth coordinate.
        labels for 3d box (basis, centroid, size) are in upright depth coordinate.
        2d boxes are in image coordinate

        We generate frustum point cloud and 3d box in upright camera coordinate
    '''

    def __init__(self, calib_filepath):
        lines = [line.rstrip() for line in open(calib_filepath)]
        Rtilt = np.array([float(x) for x in lines[0].split(' ')])
        self.Rtilt = np.reshape(Rtilt, (3,3), order='F')
        K = np.array([float(x) for x in lines[1].split(' ')])
        self.K = np.reshape(K, (3,3), order='F')
        self.f_u = self.K[0,0]
        self.f_v = self.K[1,1]
        self.c_u = self.K[0,2]
        self.c_v = self.K[1,2]
   
    def project_upright_depth_to_camera(self, pc):
        ''' project point cloud from depth coord to camera coordinate
            Input: (N,3) Output: (N,3)
        '''
        # Project upright depth to depth coordinate
        pc2 = np.dot(np.transpose(self.Rtilt), np.transpose(pc[:,0:3])) # (3,n)
        return flip_axis_to_camera(np.transpose(pc2))

    def project_upright_depth_to_image(self, pc):
        ''' Input: (N,3) Output: (N,2) UV and (N,) depth '''
        pc2 = self.project_upright_depth_to_camera(pc)
        uv = np.dot(pc2, np.transpose(self.K)) # (n,3)
        uv[:,0] /= uv[:,2]
        uv[:,1] /= uv[:,2]
        return uv[:,0:2], pc2[:,2]

    def project_upright_depth_to_upright_camera(self, pc):
        return flip_axis_to_camera(pc)

    def project_upright_camera_to_upright_depth(self, pc):
        return flip_axis_to_depth(pc)

    def project_image_to_camera(self, uv_depth):
        n = uv_depth.shape[0]
        x = ((uv_depth[:,0]-self.c_u)*uv_depth[:,2])/self.f_u
        y = ((uv_depth[:,1]-self.c_v)*uv_depth[:,2])/self.f_v
        pts_3d_camera = np.zeros((n,3))
        pts_3d_camera[:,0] = x
        pts_3d_camera[:,1] = y
        pts_3d_camera[:,2] = uv_depth[:,2]
        return pts_3d_camera

    def project_image_to_upright_camerea(self, uv_depth):
        pts_3d_camera = self.project_image_to_camera(uv_depth)
        pts_3d_depth = flip_axis_to_depth(pts_3d_camera)
        pts_3d_upright_depth = np.transpose(np.dot(self.Rtilt, np.transpose(pts_3d_depth)))
        return self.project_upright_depth_to_upright_camera(pts_3d_upright_depth)

def flip_axis_to_camera(pc):
    ''' Flip X-right,Y-forward,Z-up to X-right,Y-down,Z-forward
        Input and output are both (N,3) array
    '''
    pc2 = np.copy(pc)
    pc2[:,[0,1,2]] = pc2[:,[0,2,1]] # cam X,Y,Z = depth X,-Z,Y
    pc2[:,1] *= -1
    return pc2

def rotx(t):
    """Rotation about the x-axis."""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[1,  0,  0],
                     [0,  c, -s],
                     [0,  s,  c]])


def roty(t):
    """Rotation about the y-axis."""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c,  0,  s],
                     [0,  1,  0],
                     [-s, 0,  c]])


def rotz(t):
    """Rotation about the z-axis."""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s,  0],
                     [s,  c,  0],
                     [0,  0,  1]])

def write_oriented_bbox_wireframe(scene_bbox, out_filename):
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

    # Create a list to hold all meshes
    meshes = []
    line_radius = 0.01  # Radius of the wireframe lines
    
    for box in scene_bbox:
        center = box[:3]
        lengths = box[3:6]
        heading = box[6]     
        rotation = heading2rotmat(heading)
        vertices = get_box_vertices(center, lengths, rotation)
        
        # Define the 12 edges of the box
        edges = [
            [0,1],[1,2],[2,3],[3,0],  # Bottom
            [4,5],[5,6],[6,7],[7,4],  # Top
            [0,4],[1,5],[2,6],[3,7]   # Sides
        ]
        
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
    mesh_list.export(out_filename)
    
    return

def _write_ply(points, out_filename):
    point_cloud = trimesh.PointCloud(points[:, :3])  # 只取 XYZ (前3列)
    if points.shape[1] >= 6:  # 如果有 RGB 信息（后3列）
        print("colors")
        point_cloud.colors = points[:, 3:6] # 颜色归一化到 [0,1]
    point_cloud.export(out_filename)  # 导出为 PLY

def write_ply(points, filename, text=True):
    """ input: Nx3, write points to filename as PLY format. """
    points = [(points[i,0], points[i,1], points[i,2]) for i in range(points.shape[0])]
    vertex = np.array(points, dtype=[('x', 'f4'), ('y', 'f4'),('z', 'f4')])
    el = PlyElement.describe(vertex, 'vertex', comments=['vertices'])
    PlyData([el], text=text).write(filename)

def write_ply_rgb(points, colors, out_filename, num_classes=None):
    """ Color (N,3) points with RGB colors (N,3) within range [0,255] as OBJ file """
    colors = colors.astype(int)
    N = points.shape[0]
    fout = open(out_filename, 'w')
    for i in range(N):
        c = colors[i,:]
        fout.write('v %f %f %f %d %d %d\n' % (points[i,0],points[i,1],points[i,2],c[0],c[1],c[2]))
    fout.close()


def compute_box_3d(obj, calib):
    ''' Takes an object and a projection matrix (P) and projects the 3d
        bounding box into the image plane.
        Returns:
            corners_2d: (8,2) array in image coord.
            corners_3d: (8,3) array in in upright depth coord.
    '''
    center = obj.centroid

    # compute rotational matrix around yaw axis
    R = rotz(-1*obj.heading_angle)
    #b,a,c = dimension
    #print R, a,b,c
    
    # 3d bounding box dimensions
    l = obj.l # along heading arrow
    w = obj.w # perpendicular to heading arrow
    h = obj.h

    # rotate and translate 3d bounding box
    x_corners = [-l,l,l,-l,-l,l,l,-l]
    y_corners = [w,w,-w,-w,w,w,-w,-w]
    z_corners = [h,h,h,h,-h,-h,-h,-h]
    corners_3d = np.dot(R, np.vstack([x_corners, y_corners, z_corners]))
    corners_3d[0,:] += center[0]
    corners_3d[1,:] += center[1]
    corners_3d[2,:] += center[2]

    # project the 3d bounding box into the image plane
    corners_2d,_ = calib.project_upright_depth_to_image(np.transpose(corners_3d))
    #print 'corners_2d: ', corners_2d
    return corners_2d, np.transpose(corners_3d)

def compute_orientation_3d(obj, calib):
    ''' Takes an object and a projection matrix (P) and projects the 3d
        object orientation vector into the image plane.
        Returns:
            orientation_2d: (2,2) array in image coord.
            orientation_3d: (2,3) array in depth coord.
    '''
    
    # orientation in object coordinate system
    ori = obj.orientation
    orientation_3d = np.array([[0, ori[0]],[0, ori[1]],[0,0]])
    center = obj.centroid
    orientation_3d[0,:] = orientation_3d[0,:] + center[0]
    orientation_3d[1,:] = orientation_3d[1,:] + center[1]
    orientation_3d[2,:] = orientation_3d[2,:] + center[2]
    
    # project orientation into the image plane
    orientation_2d,_ = calib.project_upright_depth_to_image(np.transpose(orientation_3d))
    return orientation_2d, np.transpose(orientation_3d)


def read_calibration(calib_path):
    with open(calib_path, 'r') as f:
        lines = [line.strip() for line in f.readlines()]
    Rtilt = np.array([float(x) for x in lines[0].split()])
    Rtilt = np.reshape(Rtilt, (3, 3), order='F')
    K = np.array([float(x) for x in lines[1].split()])
    K = np.reshape(K, (3, 3), order='F')
    return Rtilt, K


def read_depth(depth_path):
    depthVis = cv2.imread(depth_path, -1)  # read 16-bit depth
    depth_raw = ((depthVis >> 3) | (depthVis << (13))) & 0xFFFF
    depth_map = depth_raw.astype(np.float32) / 1000.0  # to meters
    depth_map[depth_map > 8.0] = 8.0
    return depth_map


def read_3d_pts_general(depth_map, K, rgb_path=None):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    H, W = depth_map.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    valid = depth_map > 0

    x3 = (x - cx) * depth_map / fx
    y3 = (y - cy) * depth_map / fy
    z3 = depth_map

    x3[~valid] = np.nan
    y3[~valid] = np.nan
    z3[~valid] = np.nan

    points3d = np.stack([x3, z3, -y3], axis=-1).reshape(-1, 3)

    if rgb_path and os.path.exists(rgb_path):
        rgb_img = cv2.imread(rgb_path)[:, :, ::-1]
        rgb = rgb_img.astype(np.float32) / 255.0
    else:
        rgb = np.zeros((H, W, 3), dtype=np.float32)

    rgb = rgb.reshape(-1, 3)
    rgb[np.isnan(points3d[:, 0])] = 0
    points3d[np.isnan(points3d[:, 0])] = np.nan

    return rgb, points3d


def save_pointcloud(image_id, points3d_rgb, output_dir, num_sample=20000):
    
    base_filename = f"{image_id:06d}"
    npz_path = os.path.join(output_dir, base_filename + "pc.ply")

    # 去除 NaN 点
    valid = ~np.isnan(points3d_rgb[:, 0])
    valid_points = points3d_rgb[valid] # 仅取 xyz

    # 随机采样（默认2w点）
    replace = valid_points.shape[0] < num_sample
    choices = np.random.choice(valid_points.shape[0], num_sample, replace=replace)
    sampled_pcrgb = valid_points[choices]

    _write_ply(sampled_pcrgb, npz_path)

    return valid_points

def save_label(image_id, output_dir, img_filename, label_filename, calib_filepath, points3d_rgb ):

    calib = SUNRGBD_Calibration(calib_filepath)
    base_filename = f"{image_id:06d}"
    img_depth_path = os.path.join(output_dir, base_filename + "img_depth.jpg")
    bbox2d_path = os.path.join(output_dir, base_filename + "bbox2d.jpg")
    bbox3d_obbs_path = os.path.join(output_dir, base_filename + "bbox3d_obb.ply")
    bbox3d_lines_path = os.path.join(output_dir, base_filename + "bbox3d_line.ply")
    box3d_corners_path = os.path.join(output_dir, base_filename + "box3d_corners.ply")
    box3d_ori_path = os.path.join(output_dir, base_filename + "box3d_ori.ply")

    # Project points to image
    pc = points3d_rgb
    print('Point cloud shape:', pc.shape)
    uv,d = calib.project_upright_depth_to_image(pc[:,0:3])
    print('Point UV:', uv)
    print('Point depth:', d)
    
    import matplotlib.pyplot as plt
    cmap = plt.cm.get_cmap('hsv', 256)
    cmap = np.array([cmap(i) for i in range(256)])[:,:3]*255
    img = cv2.imread(img_filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for i in range(uv.shape[0]):
        depth = d[i]
        color = cmap[int(120.0/depth),:]
        cv2.circle(img, (int(np.round(uv[i,0])), int(np.round(uv[i,1]))), 2,
            color=tuple(color), thickness=-1)
    Image.fromarray(img).save(img_depth_path)

    # Draw 2D boxes on image
    img = cv2.imread(img_filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    lines = [line.rstrip() for line in open(label_filename)]
    objects = [SUNObject3d(line) for line in lines]


    for i,obj in enumerate(objects):
        cv2.rectangle(img, (int(obj.xmin),int(obj.ymin)),
            (int(obj.xmax),int(obj.ymax)), (0,255,0), 2)
        cv2.putText(img, '%d %s'%(i,obj.classname), (max(int(obj.xmin),15),
            max(int(obj.ymin),15)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255,0,0), 2)
    Image.fromarray(img).save(bbox2d_path )

    oriented_boxes = []
    for obj in objects:
        obb = np.zeros((7))
        obb[0:3] = obj.centroid
        # Some conversion to map with default setting of w,l,h
        # and angle in box dumping
        obb[3:6] = np.array([obj.l,obj.w,obj.h])*2 #存取bbox.npy的时候：obb[3:6] = np.array([obj.l,obj.w,obj.h])
        obb[6] = -1 * obj.heading_angle #存取bbox.npy的时候： obb[6] = obj.heading_angle
        print('Object cls, heading, l, w, h:',\
                obj.classname, obj.heading_angle, obj.l, obj.w, obj.h)
        oriented_boxes.append(obb)
    if len(oriented_boxes)>0:
        oriented_boxes = np.vstack(tuple(oriented_boxes))
        write_oriented_bbox(oriented_boxes,
            bbox3d_obbs_path)
        write_oriented_bbox_wireframe(oriented_boxes,
            bbox3d_lines_path)
    else:
        print('-'*30)
        return

    # Draw 3D boxes on depth points
    box3d = []
    ori3d = []
    for obj in objects:
        corners_3d_image, corners_3d = compute_box_3d(obj, calib)
        ori_3d_image, ori_3d = compute_orientation_3d(obj, calib)
        print('Corners 3D: ', corners_3d)
        box3d.append(corners_3d)
        ori3d.append(ori_3d)
    pc_box3d = np.concatenate(box3d, 0)
    pc_ori3d = np.concatenate(ori3d, 0)
    print(pc_box3d.shape)
    print(pc_ori3d.shape)
    write_ply(pc_box3d, box3d_corners_path)
    write_ply(pc_ori3d, box3d_ori_path)
    print('-'*30)
    print('Point clouds and bounding boxes saved to PLY files under %s'%(output_dir))
    print('Type anything to continue to the next sample...')

def save_pcs(image_id, points3d_rgb, out_name, output_dir, num_sample=20000, ):
    
    base_filename = f"{image_id:06d}"
    npz_path = os.path.join(output_dir, base_filename + name)
    valid_points = points3d_rgb

    # 随机采样（默认2w点）
    replace = valid_points.shape[0] < num_sample
    choices = np.random.choice(valid_points.shape[0], num_sample, replace=replace)
    sampled_pcrgb = valid_points[choices]

    _write_ply(sampled_pcrgb, npz_path)

    return valid_points

# -------- 示例入口 --------
if __name__ == "__main__":
    image_id = 5053

    img_path = f"/disk/deepdata/workspace/zxh_workspace/code/SUN_RGBD/votenet-main/sunrgbd/sunrgbd_trainval/SUNRGBD_RAW/image/{image_id:06d}.jpg"
    calib_path = f"/disk/deepdata/workspace/zxh_workspace/code/SUN_RGBD/votenet-main/sunrgbd/sunrgbd_trainval/SUNRGBD_RAW/calib/{image_id:06d}.txt"
    depth_path = f"/disk/deepdata/workspace/zxh_workspace/code/SUN_RGBD/votenet-main/sunrgbd/sunrgbd_trainval/SUNRGBD_RAW/depth_img/{image_id:06d}.png"
    output_dir = "/disk/deepdata/workspace/zxh_workspace/code/SUN_RGBD/votenet-main/sunrgbd/sunrgbd_trainval/SUNRGBD_RAW/vis"
    os.makedirs(output_dir, exist_ok=True)

    label_path = f"/disk/deepdata/workspace/zxh_workspace/code/CoDA_NeurIPS2023-main/Data/sunrgb_d/sunrgbd_trainval/label_v1/{image_id:06d}.txt"
    Rtilt, K = read_calibration(calib_path)
    depth_map = read_depth(depth_path)
    rgb, points3d = read_3d_pts_general(depth_map, K, img_path)
    points3d = (Rtilt @ points3d.T).T
    points3d_rgb = np.concatenate([points3d, rgb], axis=1)  # (N, 6)

    points3d_rgb = save_pointcloud(image_id, points3d_rgb, output_dir)

    save_label(image_id, output_dir, img_path, label_path, calib_path, points3d_rgb)


    coda_path = f"/disk/deepdata/workspace/zxh_workspace/code/CoDA_NeurIPS2023-main/Data/sunrgb_d/sunrgbd_v1_revised_0415/sunrgbd_pc_bbox_votes_50k_v1_all_classes_revised_0415_train/{image_id:06d}_pc.npz"
    pc_rgb = np.load(coda_path)["pc"]
    name = "_coda_pc.ply"
    save_pcs(image_id, pc_rgb, name , output_dir)

    ov3det_path = f"/disk/deepdata/workspace/zxh_workspace/code/SUN_RGBD/SUNRGBD_processed/sunrgbd_train/{image_id:06d}_pc.npz"
    pc_rgb = np.load(ov3det_path)["pc"]
    name = "_ov3det_pc.ply"
    save_pcs(image_id, pc_rgb, name, output_dir)





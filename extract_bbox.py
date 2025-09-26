from multiprocessing import Pool
import os
import shutil

def worker(args):
    """多进程工作函数"""
    src_path, dst_folder = args
    dst_path = os.path.join(dst_folder, os.path.basename(src_path))
    
    # 处理重名文件
    counter = 1
    while os.path.exists(dst_path):
        base, ext = os.path.splitext(os.path.basename(src_path))
        dst_path = os.path.join(dst_folder, f"{base}_{counter}{ext}")
        counter += 1
    
    shutil.copy2(src_path, dst_path)
    return src_path

def fast_copy_files(src_folder, dst_folder, extensions, workers=4):
    """多进程加速版"""
    os.makedirs(dst_folder, exist_ok=True)
    tasks = []
    
    for root, _, files in os.walk(src_folder):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                tasks.append((os.path.join(root, file), dst_folder))
    
    with Pool(workers) as p:
        results = p.map(worker, tasks)
    
    print(f"Copied {len(results)} files to {dst_folder}")

# 使用示例
fast_copy_files(
    src_folder="/disk/deepdata/workspace/zxh_workspace/dataset/scannet_25k_output_20class_depth_refine_pc_refine/scannet_frames_25k_20cls",
    dst_folder="/disk/deepdata/workspace/zxh_workspace/dataset/scannet_25k_output_20class_depth_refine_pc_refine/bbox_pseudo",
    extensions=["_bbox.npy"],
    workers=8  # 根据CPU核心数调整
)
# Copyright (c) Facebook, Inc. and its affiliates.
import argparse
import glob
import multiprocessing as mp
import numpy as np
import os
import tempfile
import time
import warnings
import cv2
import tqdm
import sys
import mss
import shutil
from pathlib import Path

from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.utils.logger import setup_logger

sys.path.insert(0, 'third_party/CenterNet2/')
from centernet.config import add_centernet_config
from detic.config import add_detic_config

from detic.predictor import VisualizationDemo
from scannetpp_util import make_pseudo_label_w_depth_map
#sys.path.append('/data1/code/wyq/gaussianindoor/EmbodiedOcc/Depth-Anything-V2')
from Depth_Anything_V2.depth_predictor import DepthPredictor

#from sunrgbd_util import make_pseudo_label
# Fake a video capture object OpenCV style - half width, half height of first screen using MSS
class ScreenGrab:
    def __init__(self):
        self.sct = mss.mss()
        m0 = self.sct.monitors[0]
        self.monitor = {'top': 0, 'left': 0, 'width': m0['width'] / 2, 'height': m0['height'] / 2}

    def read(self):
        img =  np.array(self.sct.grab(self.monitor))
        nf = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return (True, nf)

    def isOpened(self):
        return True
    def release(self):
        return True


def valid_dir_path(path):
    """自定义路径验证函数"""
    if not os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"路径 '{path}' 不存在或不是有效目录")
    return path

def safe_create_dir(tgt_path):
    """
    安全创建目录（面向对象写法）
    
    参数:
        tgt_path (str/Path): 目标路径
        
    返回:
        bool: True表示目录已存在或创建成功，False表示创建失败
    """
    try:
        path = Path(tgt_path)
        path.mkdir(parents=True, exist_ok=True)  # 自动创建多级目录
        if not path.exists():  # 二次验证
            raise RuntimeError("未知的目录创建失败")
        return True
    except Exception as e:
        print(f"创建目录失败: {tgt_path}\n错误类型: {type(e).__name__}\n错误信息: {str(e)}")
        return False

# constants
WINDOW_NAME = "Detic"

def setup_cfg(args):
    cfg = get_cfg()
    if args.cpu:
        cfg.MODEL.DEVICE="cpu"
    add_centernet_config(cfg)
    add_detic_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    # Set score_threshold for builtin models
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = args.confidence_threshold
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = 'rand' # load later
    if not args.pred_all_class:
        cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
    cfg.freeze()
    return cfg


def get_parser():
    parser = argparse.ArgumentParser(description="Detectron2 demo for builtin configs")
    parser.add_argument(
        "--config-file",
        default="configs/quick_schedules/mask_rcnn_R_50_FPN_inference_acc_test.yaml",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--webcam", help="Take inputs from webcam.")
    parser.add_argument("--cpu", action='store_true', help="Use CPU only.")
    parser.add_argument("--video-input", help="Path to video file.")
    parser.add_argument(
        "--input",
        nargs="+",
        help="A list of space separated input images; "
        "or a single glob pattern such as 'directory/*.jpg'",
    )
    parser.add_argument(
        "--output",
        help="A file or directory to save output visualizations. "
        "If not given, will show output in an OpenCV window.",
    )
    parser.add_argument(
        "--vocabulary",
        default="lvis",
        choices=['lvis', 'openimages', 'objects365', 'coco', 'custom'],
        help="",
    )
    parser.add_argument(
        "--form",
        default="Coda",
        choices=['Ov3det', 'Coda'],
        help="",
    )
    parser.add_argument(
        "--class_id",
        default="custom",
        choices=['custom', 'nyu40id'],
        help="",
    )
    parser.add_argument(
        "--custom_vocabulary",
        default="",
        help="",
    )
    parser.add_argument("--pred_all_class", action='store_true')
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum score for instance predictions to be shown",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options using the command-line 'KEY VALUE' pairs",
        default=[],
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--flag_depthanything_as_gt",
        action="store_true",
        help="path to config file",
    )
    parser.add_argument(
        "--depth_map_mask",
        action="store_true",
        help="path to config file",
    )
    parser.add_argument(
        "--floor_mask_in_pc",
        action="store_true",
        help="path to config file",
    )
    parser.add_argument(
        "--floor_mask_in_ins",
        action="store_true",
        help="path to config file",
    )

    parser.add_argument(
        "--seg_map_mask",
        action="store_true",
        help="path to config file",
    )
    parser.add_argument(
        "--out_bbox_with_color",
        action="store_true",
        help="path to config file",
    ) 
    parser.add_argument(
        "--out_bbox_with_line",
        action="store_true",
        help="path to config file",
    ) 
    # 新添加的输入文件夹路径参数
    parser.add_argument(
        "--src_path",
        type=valid_dir_path,  # 使用自定义验证
        required=True,
        help="输入文件夹路径，包含需要处理的图像文件（支持JPG/PNG/JPEG等格式）"
    )
    # 新添加的输入文件夹路径参数
    parser.add_argument(
        "--tgt_path",
        type=str,  # 使用自定义验证
        required=True,
        help="输入文件夹路径，包含需要处理的图像文件（支持JPG/PNG/JPEG等格式）"
    )

    return parser


def test_opencv_video_format(codec, file_ext):
    with tempfile.TemporaryDirectory(prefix="video_format_test") as dir:
        filename = os.path.join(dir, "test_file" + file_ext)
        writer = cv2.VideoWriter(
            filename=filename,
            fourcc=cv2.VideoWriter_fourcc(*codec),
            fps=float(30),
            frameSize=(10, 10),
            isColor=True,
        )
        [writer.write(np.zeros((10, 10, 3), np.uint8)) for _ in range(30)]
        writer.release()
        if os.path.isfile(filename):
            return True
        return False

def load_formatted_ids(txt_path, num_digits=6):
    with open(txt_path, 'r') as f:
        ids = [line.strip() for line in f if line.strip()]
    # 格式化为零填充，例如 1 → '000001'
    formatted_ids = [id.zfill(num_digits) for id in ids]
    return formatted_ids



if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    args = get_parser().parse_args()
    setup_logger(name="fvcore")
    logger = setup_logger()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)
    demo = VisualizationDemo(cfg, args)

    depth_predictor = DepthPredictor(
        flag_depthbranch=True,
        flag_depthanything_as_gt=True
    )

    nyu40ids_semseg = np.array(
        [33, 4, 5, 6, 17, 7, 3, 10, 18, 34, 36, 24, 14, 32, 12, 8, 16, 29, 35, 37]
    )
    index_dict = {
        i: nyu40id for i, nyu40id in enumerate(list(nyu40ids_semseg))
    }

    # 场景列表文件
    split_file = "/data/lijw/scannetpp/splits/nvs_sem_train.txt"
    with open(split_file, "r") as f:
        scene_dirs = [line.strip() for line in f if line.strip()]

    # 控制处理范围
    start_cnt, end_cnt = 0, len(scene_dirs)  # 可根据需要修改
    scene_dirs = scene_dirs[start_cnt:end_cnt]
    print(f"已加载的场景个数：{len(scene_dirs)}")

    img_list = []
    for scene_id in scene_dirs:
        scene_img_dir = os.path.join(args.src_path, scene_id, "dslr", "resized_images")
        if not os.path.isdir(scene_img_dir):
            print(f"跳过不存在的目录: {scene_img_dir}")
            continue
        print(scene_img_dir)
        for img_name in sorted(os.listdir(scene_img_dir)):
            if img_name.endswith(".jpg") or img_name.endswith(".JPG"):
                img_path = os.path.join(scene_img_dir, img_name)
                img_list.append((scene_id, img_name, img_path))
                break # 每个场景只加载一个图像
    print(f"已加载的图片个数：{len(img_list)}")

    for scene_id, img_name, path in tqdm.tqdm(img_list, disable=not args.output):
        img_index = os.path.splitext(img_name)[0]
        out_scene_dir = os.path.join(args.tgt_path, scene_id)
        safe_create_dir(out_scene_dir)

        outimg_filename = os.path.join(out_scene_dir, f"{img_index}.jpg")
        # 暂时注释掉，从头开始处理
        # if os.path.exists(os.path.join(out_scene_dir, f"{img_index}_bbox.npy")):
        #     print(f"{img_index} already processed")
        #     continue

        print(f"Processing {scene_id}/{img_index} ...")
        shutil.copy(path, outimg_filename)

        img = read_image(path, format="BGR")
        start_time = time.time()
        predictions, visualized_output = demo.run_on_image(img)
        print("predictions:", predictions)

        instances = predictions["instances"]
        classes = np.asarray(instances.pred_classes.cpu().detach().numpy()) if instances.has("pred_classes") else None
        classes_ny40 = np.array([index_dict.get(x, -1) for x in classes])
        masks = np.asarray(instances.pred_masks.cpu().detach().numpy())

        logger.info(
            "{}: {} in {:.2f}s".format(
                path,
                "detected {} instances".format(len(predictions["instances"]))
                if "instances" in predictions
                else "finished",
                time.time() - start_time,
            )
        )

        if len(predictions["instances"]) > 0:
            depth_map = depth_predictor.predict_depth_scannetpp(path, 1168)
            print("深度图形状:", depth_map.shape)
            print("深度范围:", depth_map.min(), "-", depth_map.max())

            camera_dir = os.path.join(args.src_path, scene_id, "dslr", "colmap")
            if args.class_id == "nyu40id":
                make_pseudo_label_w_depth_map(args, camera_dir, out_scene_dir, classes_ny40, masks, path, depth_map)
            else:
                make_pseudo_label_w_depth_map(args, camera_dir, out_scene_dir, classes, masks, path, depth_map)
        else:
            all_bbox = np.zeros((0, 8), dtype=np.float32)
            pseudo_label_filename = os.path.join(out_scene_dir, f"{img_index}_bbox.npy")
            np.save(pseudo_label_filename, all_bbox)
            print("no bbox! creating empty bbox file")

        logger.info(
            "{}: {} in {:.2f}s".format(
                path,
                "make pseudo_label {} instances".format(len(predictions["instances"]))
                if "instances" in predictions
                else "finished",
                time.time() - start_time,
            )
        )

        if args.output:
            visualized_output.save(os.path.join(out_scene_dir, f"{img_index}_pred.jpg"))
        else:
            cv2.namedWindow("window", cv2.WINDOW_NORMAL)
            cv2.imshow("window", visualized_output.get_image()[:, :, ::-1])
            if cv2.waitKey(0) == 27:
                break
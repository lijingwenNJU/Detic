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
from sunrgbd_util import make_pseudo_label_w_depth_map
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
    # 初始化预测器
    depth_predictor = DepthPredictor(
        flag_depthbranch=True,
        flag_depthanything_as_gt=True
    )
    #"标准18类"
    # id_to_nyu40id = {'wall': 1, 'chair': 5, 'books': 23, 'floor': 2, 'door': 8, 'otherprop': 40, 'window': 9,\
    #                  'table': 7, 'otherfurniture': 39, 'pillow': 18, 'picture': 11, 'ceiling': 22, 'box': 29, \
    #                  'cabinet': 3, 'desk': 14, 'shelves': 15, 'towel': 27, 'sofa': 6, 'sink': 34, 'lamp': 35, \
    #                  'bed': 4, 'bookshelf': 10, 'mirror': 19, 'curtain': 16, 'whiteboard': 30, 'toilet': 33, \
    #                  'bag': 37, 'clothes': 21, 'night stand': 32, 'television': 25, 'dresser': 17,\
    #                  'refridgerator': 24, 'shower curtain': 28, 'bathtub': 36, 'counter': 12, 'otherstructure': 38, \
    #                  'floor mat': 20, 'paper': 26, 'person': 31, 'blinds': 13}
    # train_range_list = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
    # # 生成字典：{index: value}
    # index_dict = dict(enumerate(train_range_list))
    nyu40ids_semseg = np.array(
    [33, 4, 5, 6, 17, 7, 3, 10, 18, 34, 36, 24, 14, 32, 12, 8, 16, 29, 35, 37]
    )
    index_dict = {
        i: nyu40id for i, nyu40id in enumerate(list(nyu40ids_semseg))
    }

     
    src_path = args.src_path # Replace it with the path to scannet_frames_25k
    tgt_path = args.tgt_path # Replace it with the path to output path,(e.g. ./scannet_frames_25k_20cls_train)
    # 使用示例
    tgt_path = Path(tgt_path)
    if safe_create_dir(tgt_path):
        print("目录准备就绪")
    else:
        print("目录创建失败，请检查权限或路径格式")

    split_list_path = "./datasets/sunrgbd/OFFICIAL_SUNRGBD/SUNRGBD_RAW/train_data_idx.txt"
    # 加载并格式化 ID
    scene_lib = load_formatted_ids(split_list_path)
    # （可选）筛选仅存在于目录中的
    #scene_lib = [sid for sid in scene_lib if os.path.isdir(os.path.join(sunrgbd_dir, sid))]

    """
    如果需要开多个进程做并行化处理，可以在这里限定此进程的处理数量
    """
    start_cnt, end_cnt = 0, len(scene_lib)
    scene_lib = scene_lib[start_cnt: end_cnt]

    img_list=[]
    for cur_scene in scene_lib:
        cur_scene_path = [os.path.join(src_path, "image", f"{cur_scene}.jpg")]       
        img_list.extend(cur_scene_path)
    
    #import pdb;pdb.set_trace()

    if args.input: #['desk']

        for path in tqdm.tqdm(img_list, disable=not args.output):

            #scene_name = path.split("/")[-3] #'scene0000_00'
            img_index = path.split("/")[-1].split(".")[0] #'000000'          
            img_name = "%s"%(img_index) #'scene0000_00_000000'

            if os.path.exists(os.path.join(tgt_path,"%s_bbox.npy"%(img_name))):
                print("%s already processed"%(img_name))
                continue
                
            print("Processing %s ... "%(img_index))
            outimg_filename = os.path.join(tgt_path,"%s.jpg"%(img_name))
            shutil.copy(path, outimg_filename)
            # continue
            

            img = read_image(path, format="BGR")
            start_time = time.time()
            #import pdb;pdb.set_trace()
            predictions, visualized_output = demo.run_on_image(img)
            #import pdb;pdb.set_trace()
            # for key,value in predictions.items():
                # print(key,value)
            instances = predictions["instances"]
            classes = np.asarray(instances.pred_classes.cpu().detach().numpy()) if instances.has("pred_classes") else None
            classes_ny40 = np.array([index_dict.get(x, -1) for x in classes])
            #import pdb;pdb.set_trace()
            masks = np.asarray(instances.pred_masks.cpu().detach().numpy()) #(15, 968, 1296)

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
                
                depth_map = depth_predictor.predict_depth_sunrgbd(path, 518)# 获取深度预测
                
                print("深度图形状:", depth_map.shape)
                print("深度范围:", depth_map.min(), "-", depth_map.max())# 使用深度图
                if args.class_id=="nyu40id" :
                    make_pseudo_label_w_depth_map(args, src_path, tgt_path, classes_ny40, masks, path, depth_map)
                else:
                    make_pseudo_label_w_depth_map(args, src_path, tgt_path, classes, masks, path, depth_map)
            else: #os.path.join(tgt_path,"%s_bbox.npy"%(img_name))
                # 创建空的边界框数组 (0行, 8列)
                all_bbox = np.zeros((0, 8), dtype=np.float32)
                pseudo_label_filename = os.path.join(tgt_path,"%s_bbox.npy"%(img_name))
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

            if args.output: #out
                img_index = path.split("/")[-1].split(".")[0]
                #图片上的框
                visualized_output.save(os.path.join(tgt_path,"%s_pred.jpg"%(img_index)))
                # shutil.copy(path, os.path.join(tgt_path,"%s.jpg"%(img_name)))
            else:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
                if cv2.waitKey(0) == 27:
                    break  # esc to quit
            # input()
    
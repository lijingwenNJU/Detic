import argparse
import os
import sys

import numpy as np
import json
import torch
from PIL import Image

import matplotlib.pyplot as plt
from pycocotools import mask
from skimage.measure import find_contours
from shapely.geometry import Polygon

sys.path.append(os.path.join(os.getcwd(), "GroundingDINO"))
sys.path.append(os.path.join(os.getcwd(), "segment_anything"))


# Grounding DINO
import GroundingDINO.groundingdino.datasets.transforms as T
from GroundingDINO.groundingdino.models import build_model
from GroundingDINO.groundingdino.util.slconfig import SLConfig
from GroundingDINO.groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap


# segment anything
from segment_anything import (
    sam_model_registry,
    sam_hq_model_registry,
    SamPredictor
)
import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
import os
import clip
from PIL import Image
import torchvision.transforms as transforms
from torchvision.ops import box_convert
from torchvision.models.detection.transform import resize_boxes


def load_image(image_path):
    # load image
    image_pil = Image.open(image_path).convert("RGB")  # load image
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image, _ = transform(image_pil, None)  # 3, h, w
    return image_pil, image


def load_model(model_config_path, model_checkpoint_path, bert_base_uncased_path, device):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    args.bert_base_uncased_path = bert_base_uncased_path
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    load_res = model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    #print(load_res)
    _ = model.eval()
    return model


def get_grounding_output(model, image, caption, box_threshold, text_threshold, with_logits=True, device="cpu"):
    caption = caption.lower()
    caption = caption.strip()
    if not caption.endswith("."):
        caption = caption + "."
    model = model.to(device)
    image = image.to(device)
    
    with torch.no_grad():
        outputs = model(image[None], captions=[caption])

    logits = outputs["pred_logits"].cpu().sigmoid()[0]  # (nq, 256)
    boxes = outputs["pred_boxes"].cpu()[0]  # (nq, 4)
    logits.shape[0]

    # filter output
    logits_filt = logits.clone()
    boxes_filt = boxes.clone()
    filt_mask = logits_filt.max(dim=1)[0] > box_threshold
    logits_filt = logits_filt[filt_mask]  # num_filt, 256
    boxes_filt = boxes_filt[filt_mask]  # num_filt, 4
    logits_filt.shape[0]

    # get phrase
    tokenlizer = model.tokenizer
    tokenized = tokenlizer(caption)
    # build pred
    pred_phrases = []
    for logit, box in zip(logits_filt, boxes_filt):
        pred_phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenlizer)
        if with_logits:
            pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")
        else:
            pred_phrases.append(pred_phrase)

    return boxes_filt, pred_phrases


def save_mask_data(output_path, mask_list, image_path, save_path,
                     color=(0, 255, 0), alpha=0.4):
    # Remove the dimension of size 1 (convert 12*1*968*1296 to 12*968*1296)
    mask_list = mask_list.squeeze(1)
    #np.save(output_path, mask_list.cpu().numpy())
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # 确认掩膜为 bool
    mask_bool = mask_list[0].cpu().numpy().astype(bool)
    overlay = img.copy()
    overlay[mask_bool] = color  # 设置 mask 区域颜色

    # 混合图像
    vis = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

    # 保存图像
    cv2.imwrite(save_path, vis)
    print(f"Saved overlay image to {save_path}")

def draw_masks(image, masks, colors, alpha=0.5):
    vis = image.copy()
    for mask, color in zip(masks, colors):
        color = np.array(color, dtype=np.uint8)
        overlay = vis.copy()
        overlay[mask] = color
        vis = cv2.addWeighted(vis, 1-alpha, overlay, alpha, 0)
    return vis

def load_formatted_ids(txt_path, num_digits=6):
    with open(txt_path, 'r') as f:
        ids = [line.strip() for line in f if line.strip()]
    # 格式化为零填充，例如 1 → '000001'
    formatted_ids = [id.zfill(num_digits) for id in ids]
    return formatted_ids

if __name__ == "__main__":

    parser = argparse.ArgumentParser("Grounded-Segment-Anything Demo", add_help=True)
    parser.add_argument("--config", type=str, required=True, help="path to config file")
    parser.add_argument(
        "--grounded_checkpoint", type=str, required=True, help="path to checkpoint file"
    )
    parser.add_argument(
        "--sam_version", type=str, default="vit_h", required=False, help="SAM ViT version: vit_b / vit_l / vit_h"
    )
    parser.add_argument(
        "--sam_checkpoint", type=str, required=False, help="path to sam checkpoint file"
    )
    parser.add_argument(
        "--sam_hq_checkpoint", type=str, default=None, help="path to sam-hq checkpoint file"
    )
    parser.add_argument(
        "--use_sam_hq", action="store_true", help="using sam-hq for prediction"
    )

    parser.add_argument("--box_threshold", type=float, default=0.3, help="box threshold")
    parser.add_argument("--text_threshold", type=float, default=0.25, help="text threshold")

    parser.add_argument("--device", type=str, default="cpu", help="running on cpu only!, default=False")
    parser.add_argument("--bert_base_uncased_path", type=str, required=False, help="bert_base_uncased model path, default=False")
    args = parser.parse_args()

    # cfg
    config_file = args.config  # change the path of the model config file
    grounded_checkpoint = args.grounded_checkpoint  # change the path of the model
    sam_version = args.sam_version
    sam_checkpoint = args.sam_checkpoint
    sam_hq_checkpoint = args.sam_hq_checkpoint
    use_sam_hq = args.use_sam_hq
    box_threshold = args.box_threshold
    text_threshold = args.text_threshold
    device = args.device
    bert_base_uncased_path = args.bert_base_uncased_path


    # load model
    model = load_model(config_file, grounded_checkpoint, bert_base_uncased_path, device=device)

    # initialize SAM
    if use_sam_hq:
        predictor = SamPredictor(sam_hq_model_registry[sam_version](checkpoint=sam_hq_checkpoint).to(device))
    else:
        predictor = SamPredictor(sam_model_registry[sam_version](checkpoint=sam_checkpoint).to(device))


    #这里定义了所有类别，可以改动
    prompts=["floor"]
    #更改
    sunrgbd_dir = "/disk/deepdata/workspace/zxh_workspace/code/Detic-main/datasets/sunrgbd/OFFICIAL_SUNRGBD/SUNRGBD_RAW"
    #output_dir = "/disk/deepdata/workspace/zxh_workspace/dataset/scannet_25k_mask_floor/"
    #os.makedirs(output_dir, exist_ok=True)
    id_txt_path = os.path.join(sunrgbd_dir, "all_data_idx.txt")
     
    # 加载并格式化 ID
    scene_lib = load_formatted_ids(id_txt_path)
    # （可选）筛选仅存在于目录中的
    #scene_lib = [sid for sid in scene_lib if os.path.isdir(os.path.join(sunrgbd_dir, sid))]

    """
    如果需要开多个进程做并行化处理，可以在这里限定此进程的处理数量
    """
    start_cnt, end_cnt = 0, len(scene_lib)
    scene_lib = scene_lib[start_cnt: end_cnt]

    dataset = []
    #scene0705_01_000400_floor_mask.npy
    for scene_name in scene_lib:
        img_path = os.path.join(sunrgbd_dir, "image", f"{scene_name}.jpg")
        output_dir = os.path.join(sunrgbd_dir, "floor_mask_debug")
        os.makedirs(output_dir, exist_ok=True)

        npy_path = os.path.join(output_dir, f"{scene_name}.npy")
        rgb_path = os.path.join(output_dir, f"{scene_name}.jpg")
        # # 按 '/' 分割路径，并提取 scene0000_00 和 001000（去掉 .jpg）
        # scene_name = img_path.split('/')[-2]  # scene0000_00
        # frame_num = img_path.split('/')[-1].split('.')[0]  # 001000
        # 如果路径存在了，就不重复保存了
        #np_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+".npy")#os.path.join(output_dir, os.path.basename(filename).split('.')[0]+".npy")
        if os.path.exists(npy_path):
            print(npy_path, "exists, skip...")
            continue
        print("Processing", scene_name )

        # load image
        image_pil, image = load_image(img_path)
        for text_prompt in prompts:                
            # run grounding dino model
            boxes_filt, pred_phrases = get_grounding_output(
                model, image, text_prompt, box_threshold, text_threshold, device=device)
            
            image1 = cv2.imread(img_path)
            image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
            predictor.set_image(image1)

            size = image_pil.size
            H, W = size[1], size[0]
            for i in range(boxes_filt.size(0)):
                boxes_filt[i] = boxes_filt[i] * torch.Tensor([W, H, W, H])
                boxes_filt[i][:2] -= boxes_filt[i][2:] / 2
                boxes_filt[i][2:] += boxes_filt[i][:2]

            boxes_filt = boxes_filt.cpu()
            transformed_boxes = predictor.transform.apply_boxes_torch(boxes_filt, image1.shape[:2]).to(device)
            masks, _, _ = predictor.predict_torch(
                point_coords = None,
                point_labels = None,
                boxes = transformed_boxes.to(device),
                multimask_output = False,)              

            if masks is None: # 没预测出来东西，就什么都不做
                continue
            print("masks:")
            print(masks.shape)
            save_mask_data(npy_path, masks, img_path, rgb_path)

                
                

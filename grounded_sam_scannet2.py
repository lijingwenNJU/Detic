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
    #print("image_path")
    #print("+++++++++++++++++++++++++++")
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
    print(load_res)
    _ = model.eval()
    return model


def get_grounding_output(model, image, caption, box_threshold, text_threshold, with_logits=True, device="cpu"):
    caption = caption.lower()
    caption = caption.strip()
    if not caption.endswith("."):
        caption = caption + "."
    model = model.to(device)
    print("++++++++++++++++++++")
    print(type(image)) 
    #image = torch.from_numpy(image)
    image = image.to(device)
    
    with torch.no_grad():
        outputs = model(image[None], captions=[caption])
        #import pdb;pdb.set_trace()
    #import pdb;pdb.set_trace()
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

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_box(box, ax, label):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))
    ax.text(x0, y0, label)

def save_mask_data(output_path, mask_list, box_list, label_list):
    # Remove the dimension of size 1 (convert 12*1*968*1296 to 12*968*1296)
    mask_list = mask_list.squeeze(1)
    #print(f"Modified mask_list shape: {mask_list.shape}")
    #print(mask_list)
    # Save the modified mask_list as a .npy file
    np.save(output_path, mask_list.cpu().numpy())

"""
def save_mask_data(output_dir, mask_list, box_list, label_list):
    value = 0  # 0 for background

    mask_img = torch.zeros(mask_list.shape[-2:])
    for idx, mask in enumerate(mask_list):
        mask_img[mask.cpu().numpy()[0] == True] = value + idx + 1
    plt.figure(figsize=(10, 10))
    plt.imshow(mask_img.numpy())
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, 'mask.jpg'), bbox_inches="tight", dpi=300, pad_inches=0.0)

    json_data = [{
        'value': value,
        'label': 'background'
    }]
    for label, box in zip(label_list, box_list):
        value += 1
        name, logit = label.split('(')
        logit = logit[:-1] # the last is ')'
        json_data.append({
            'value': value,
            'label': name,
            'logit': float(logit),
            'box': box.numpy().tolist(),
        })
    with open(os.path.join(output_dir, 'mask.json'), 'w') as f:
        json.dump(json_data, f)
"""
"""
def save_mask_data(output_dir, mask_list, box_list, label_list, image_id=1):
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    coco_data["images"].append({
        "id": image_id,
        "file_name": "mask.jpg",
        "width": mask_list.shape[-1],
        "height": mask_list.shape[-2],
    })

    category_map = {}
    category_id = 1
    for label in label_list:
        name, logit = label.split('(')
        logit = logit[:-1]
        if name not in category_map:
            category_map[name] = category_id
            coco_data["categories"].append({
                "id": category_id,
                "name": name,
                "supercategory": "none"
            })
            category_id += 1

    mask_img = torch.zeros(mask_list.shape[-2:])
    for idx, mask in enumerate(mask_list):
        mask_img[mask.cpu().numpy()[0] == True] = idx + 1

    plt.figure(figsize=(10, 10))
    plt.imshow(mask_img.numpy())
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, 'mask.jpg'), bbox_inches="tight", dpi=300, pad_inches=0.0)

    annotation_id = 1
    for idx, (label, box) in enumerate(zip(label_list, box_list)):
        name, logit = label.split('(')
        logit = logit[:-1]
        category_id = category_map[name]

        # 转换为 COCO 格式的 bbox
        bbox = box.numpy().tolist()
        bbox = [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]

        # 获取多边形坐标
        mask_array = mask_img.numpy() == idx + 1
        contours = find_contours(mask_array, 0.5)

        # 如果存在多个轮廓，选择第一个
        segmentation = []
        if len(contours) > 0:
            for contour in contours[0]:  # 遍历每个轮廓
                segmentation.append([float(coord) for coord in contour.flatten()])  # 确保转换为float列表

        # 如果没有找到轮廓, 跳过此注释
        if len(segmentation) == 0:
            continue

        # 计算面积 (使用 shapely 库)
        area = 0
        try:
            #print(segmentation)
            #print(segmentation[0])
            poly = Polygon(segmentation)  # 这里只使用第一个轮廓计算面积
            area = poly.area
        except Exception as e:
            print(f"Error in polygon area calculation: {e}")
            area = 0
        
        #for i, contour in enumerate(segmentation):
        #    segmentation[i][0], segmentation[i][1] = contour[1], contour[0]

        coco_data["annotations"].append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": segmentation,
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
        })
        annotation_id += 1

    with open(os.path.join(output_dir, 'mask.json'), 'w') as f:
        json.dump(coco_data, f)
"""

# 初始化 CLIP
clip_device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load(name="/disk/deepdata/workspace/zxh_workspace/code/Grounded-Segment-Anything/CLIP/pretrain_models/ViT-B-32.pt", device=clip_device)

# 预定义的单词表
#words = np.load("scannet_200_classname_no_wall_floor.npy")
#words = np.delete(words, np.where((words == 'object') | (words == 'person')))
words = ["cabinet", "bed", "chair" ,"sofa", "table",\
        "door", "window" ,"bookshelf" ,"picture", "counter" ,\
        "desk", "curtain" ,"refrigerator", "showercurtrain" ,"toilet",\
        "sink" ,"bathtub", "garbage bin"]
# words = ["chair", "table", "door", "couch", "cabinet", \
#          "shelf", "desk", "office chair", "bed", "pillow", \
#          "sink", "picture", "window", "toilet", "bookshelf",\
#          "monitor", "curtain", "book", "armchair", "coffee table",\
#         "box", "refrigerator", "lamp", "kitchen cabinet", "towel", \
#         "clothes", "tv", "nightstand", "counter", "dresser", \
#         "stool", "cushion", "plant", "ceiling", "bathtub", \
#         "end table", "dining table", "keyboard", "bag", "backpack", \
#         "toilet paper", "printer", "tv stand", "whiteboard", "blanket", \
#         "shower curtain", "trash can", "closet", "stairs", "microwave", \
#         "stove", "shoe", "computer tower", "bottle", "bin", \
#         "ottoman", "bench", "board", "washing machine", "mirror", \
#         "copier", "basket", "sofa chair", "file cabinet", "fan",\
#         "laptop", "shower"]
descriptions = ["a photo of a " + word for word in words]
text_features = clip_model.encode_text(clip.tokenize(descriptions).to(clip_device)).detach()

# 目标存储路径
#output_dir = "cropped_images"
#os.makedirs(output_dir, exist_ok=True)

def crop_and_match(image_path, boxes, dir):
    """
    裁剪目标框内的图像，并用 CLIP 进行匹配
    :param image_path: 原始图片路径
    :param boxes: 目标检测框 (tensor [x_min, y_min, x_max, y_max])
    """
    os.makedirs(dir, exist_ok=True)
    match_file = open(os.path.join(dir, "match.txt"), 'w')
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    cropped_filenames = []
    clip_pred = []

    for i, box in enumerate(boxes):
        x_min, y_min, x_max, y_max = map(int, box)  # 取整数坐标
        cropped_img = image.crop((x_min, y_min, x_max, y_max))
        cropped_filename = os.path.join(dir, f"crop_{i}.jpg")
        cropped_img.save(cropped_filename)
        cropped_filenames.append(cropped_filename)

        # CLIP 编码
        clip_input = preprocess(cropped_img).unsqueeze(0).to(clip_device)
        image_feature = clip_model.encode_image(clip_input).detach()

        # 计算余弦相似度
        similarities = (image_feature @ text_features.T).softmax(dim=-1)
        category_id = similarities.argmax().item()
        best_match = descriptions[category_id]
        category_prompt = words[category_id]
        
        print(f"Crop {i}: Matched to '{best_match}'")
        match_file.writelines(f"Crop {i}: Matched to '{best_match}'\n")
        clip_pred.append(category_prompt)
    match_file.close()

    return clip_pred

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

    # make dir
    #os.makedirs(output_dir, exist_ok=True)

    # load model
    model = load_model(config_file, grounded_checkpoint, bert_base_uncased_path, device=device)

    # visualize raw image
    #image_pil.save(os.path.join(output_dir, "raw_image.jpg"))

    #这里定义了所有类别，可以改动
    prompts=["floor"]
     #

    #["chairs", "tables", "doors", "couches", "cabinets",\
    #         "shelves", "desks", "office chairs", "beds", "pillows",\
    #         "sinks", "pictures", "windows", "toilets", "bookshelves", \
    #         "monitors", "curtains", "books", "armchairs", "coffee tables", \
    #         "boxes", "refrigerators", "lamps", "kitchen cabinets", "towels",\
    #         "clothes", "tvs", "nightstands", "counters", "dressers", \
    #         "stools", "cushions", "plants", "ceilings", "bathtubs",\
    #         "end tables", "dining tables", "keyboards", "bags", "backpacks", \
    #         "toilet paper", "printers", "tv stands", "whiteboards", "blankets",\
    #         "shower curtains", "trash cans", "closets", "stairs", "microwaves",\
    #         "stoves", "shoes", "computer towers", "bottles", "bins",\
    #         "ottomans", "benches", "boards", "washing machines", "mirrors", \
    #         "copiers", "baskets", "sofa chairs", "file cabinets", "fans",\
    #         "laptops", "showers"]
    #prompts = ["chairs", "tables", "doors"]

    scannet_25k_dir = "/disk/deepdata/workspace/zxh_workspace/dataset/media/zxh/lijw/scannet_frames_25k/scannet_frames_25k/"
    scans_output_dir = "/disk/deepdata/workspace/zxh_workspace/dataset/scannet_25k_mask_floor/"
    scene_lib = os.listdir(scannet_25k_dir)
    scene_lib.sort()
    """
    如果需要开多个进程做并行化处理，可以在这里限定此进程的处理数量
    """
    start_cnt, end_cnt = 0, len(scene_lib)
    scene_lib = scene_lib[start_cnt: end_cnt]
    #scene0705_01_000400_floor_mask.npy
    for scene_name in scene_lib:
        import pdb;pdb.set_trace()
        input_dir = os.path.join(scannet_25k_dir, scene_name, "color")
        output_dir = os.path.join(scans_output_dir, scene_name, "grounded_sam2")
        os.makedirs(output_dir, exist_ok=True)

        dataset = []
        for filename in os.listdir(input_dir):
            if filename.endswith('.jpg') or filename.endswith('.png'):
                dataset.append(os.path.join(input_dir, filename))

        # Make predictions for each image and save the results
        for filename in dataset:
            # 如果路径存在了，就不重复保存了
            np_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+"_boxes.npy")#os.path.join(output_dir, os.path.basename(filename).split('.')[0]+".npy")
            if os.path.exists(np_path):
                print(np_path, "exists, skip...")
                continue
            print("Processing", filename)
            image_path = os.path.join(filename)

            # load image
            image_pil, image = load_image(image_path)
            #print(type(image)) 
            all_boxes, all_labels = [], []
            for text_prompt in prompts:
                print("********************text prompt********************")
                print(text_prompt)
                # 如果想可视化出来分割+检测的结果，可以把这个循环中所有引号注释的部分全部打开
                # run grounding dino model
                boxes_filt, pred_phrases = get_grounding_output(
                    model, image, text_prompt, box_threshold, text_threshold, device=device
                )

                #"""
                # initialize SAM
                if use_sam_hq:
                    predictor = SamPredictor(sam_hq_model_registry[sam_version](checkpoint=sam_hq_checkpoint).to(device))
                else:
                    predictor = SamPredictor(sam_model_registry[sam_version](checkpoint=sam_checkpoint).to(device))
                image1 = cv2.imread(image_path)
                image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
                predictor.set_image(image1)
                #"""
                size = image_pil.size
                H, W = size[1], size[0]
                for i in range(boxes_filt.size(0)):
                    boxes_filt[i] = boxes_filt[i] * torch.Tensor([W, H, W, H])
                    boxes_filt[i][:2] -= boxes_filt[i][2:] / 2
                    boxes_filt[i][2:] += boxes_filt[i][:2]

                boxes_filt = boxes_filt.cpu()
                all_boxes.append(boxes_filt.numpy()) #框
                all_labels.append(pred_phrases) #类别文本

                #"""
                transformed_boxes = predictor.transform.apply_boxes_torch(boxes_filt, image1.shape[:2]).to(device)

                masks, _, _ = predictor.predict_torch(
                    point_coords = None,
                    point_labels = None,
                    boxes = transformed_boxes.to(device),
                    multimask_output = False,
                )

                if masks is None: # 没预测出来东西，就什么都不做
                    continue
                
                #"""####这一行的注释需要取消，是为了生成mask留的
                
                import pdb;pdb.set_trace()
                # draw output image
                plt.figure(figsize=(10, 10))
                plt.imshow(image1)
                #print(pred_phrases)
                #(Pdb) masks.shape
                #torch.Size([1, 1, 968, 1296])
                for mask in masks:
                    show_mask(mask.cpu().numpy(), plt.gca(), random_color=True)
                #import pdb;pdb.set_trace()

                # 裁剪并且可视化，这个用的是clip
                crop_dir = np_path = os.path.join(scannet_25k_dir, scene_name, "crop", os.path.basename(filename).split('.')[0])
                clip_pred = crop_and_match(filename, boxes_filt, crop_dir)

                Sam_clip_phrases = [f"{item1}\n{item2}" for item1, item2 in zip(pred_phrases, clip_pred )] #图像框的文本部分
                #Sam_clip_phrases =

                for box, label in zip(boxes_filt, Sam_clip_phrases):
                    show_box(box.numpy(), plt.gca(), label)
                    #print(box)
                    #print(label)
                
                viz_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+ "_"+ text_prompt +".png")
                

                plt.axis('off')
                plt.savefig(
                    viz_path,
                    bbox_inches="tight", dpi=300, pad_inches=0.0
                )
                plt.close()
                #"""
            #"""#这一行也需要取消注释
            np_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+".npy")
            save_mask_data(np_path, masks, boxes_filt, pred_phrases)
            box_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+"_boxes.npy")
            np.save(box_path, np.concatenate(all_boxes, axis=0)) #所有框
            label_path = os.path.join(output_dir, os.path.basename(filename).split('.')[0]+"_labels.npy")
            np.save(label_path, np.concatenate(all_labels, axis=0)) #类别加置信度
            print(np.concatenate(all_boxes, axis=0))
            print(np.concatenate(all_labels, axis=0))
            print("Finished", filename)
            #"""#这一行也需要取消注释

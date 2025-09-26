import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch

from .metric_depth.depth_anything_v2.dpt import DepthAnythingV2

import torch
from torchvision.transforms import Compose, Normalize, ToTensor
from .transform_ import Resize, NormalizeImage, PrepareForNet

class DepthPredictor:
    def __init__(self, 
                 flag_depthbranch=True,
                 flag_depthanything_as_gt=True,
                 model_config='vitb',
                 checkpoint_path='Depth_Anything_V2/finetune_scannet_depthanythingv2.pth'):
        
        self.flag_depthbranch = flag_depthbranch
        self.flag_depthanything_as_gt = flag_depthanything_as_gt
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform_dict = Compose([
            Resize(
                width=480,
                height=480,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        
        if self.flag_depthbranch and self.flag_depthanything_as_gt:
            # 模型配置
            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
                'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
            }
            
            # 初始化模型
            self.depthanything = DepthAnythingV2(**{**model_configs['vitb'], 'max_depth':20}).to(self.device)
            
            # 加载预训练权重
            checkpoint = torch.load(checkpoint_path, map_location=self.device)['model']

            #new_state_dict = {}
            # for k, v in checkpoint.items():
            #     if k.startswith('module.'):
            #         new_key = k[len('module.'):] 
            #     else:
            #         new_key = k
            #     new_state_dict[new_key] = v
            # self.depthanything.load_state_dict(new_state_dict)

            new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
            self.depthanything.load_state_dict(new_state_dict)
            
            # 冻结梯度
            self.depthanything.requires_grad_(False)
            self.depthanything.eval()

            # 图像预处理
            self.transform = Compose([
                ToTensor(),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def preprocess_image(self, input_dir,img_path):
        """预处理输入图像"""
        scene_name = img_path.split("/")[-3]
        img_index = img_path.split("/")[-1].split(".")[0]
        
        # change path
        scannet_base_path = input_dir # Replace it with the path to scannet_frames_25k
        scene_path = os.path.join(scannet_base_path, scene_name)
        img_processed = os.path.join(scene_path,"./color",'%s.jpg'%(img_index))
        img_depthbranch = cv2.imread(img_processed)
        img_depthbranch = cv2.resize(img_depthbranch, (640, 480), interpolation=cv2.INTER_NEAREST) #torch.Size([1, 3, 490, 644])
        img_depthbranch = cv2.cvtColor(img_depthbranch, cv2.COLOR_BGR2RGB) / 255.0
        #import pdb;pdb.set_trace()
        sample= self.transform_dict({'image': img_depthbranch})
        img_depthbranch = torch.from_numpy(sample['image']).unsqueeze(0)

        return img_depthbranch.to(self.device)  # 添加batch维度

    def predict_depth(self, input_dir, image_path):
        """
        输入: PIL.Image 或 numpy数组
        返回: 深度图 numpy数组 [H, W]
        """
        if not (self.flag_depthbranch and self.flag_depthanything_as_gt):
            return None

        # 预处理
        tensor_image = self.preprocess_image(input_dir, image_path) #torch.Size([1, 480, 640, 3]) #(480, 640, 3)
        #import pdb;pdb.set_trace()
        # 推理
        with torch.no_grad():
            depth_pred = self.depthanything.infer_image(tensor_image, 480, 640, 480)
        
        return depth_pred.squeeze().cpu().numpy()  # 移除batch维度并转为numpy
    
    def preprocess_image_sunrgbd(self, img_path, input_size):
        """预处理输入图像"""    
        transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        img_depthbranch = cv2.imread(img_path)
        h, w = img_depthbranch.shape[:2]
        img_depthbranch = cv2.cvtColor(img_depthbranch, cv2.COLOR_BGR2RGB) / 255.0
        sample= transform({'image': img_depthbranch})
        img_depthbranch = torch.from_numpy(sample['image']).unsqueeze(0)

        return img_depthbranch.to(self.device), (h, w)  # 添加batch维度

    def predict_depth_sunrgbd(self, image_path, input_size ):
        """
        输入: PIL.Image 或 numpy数组
        返回: 深度图 numpy数组 [H, W]
        """
        if not (self.flag_depthbranch and self.flag_depthanything_as_gt):
            return None

        # 预处理
        tensor_image, (h, w) = self.preprocess_image_sunrgbd(image_path, input_size) #torch.Size([1, 480, 640, 3]) #(480, 640, 3)
        #import pdb;pdb.set_trace()
        # 推理
        with torch.no_grad():
            depth_pred = self.depthanything.infer_image(tensor_image, h, w, 518)
        
        return depth_pred.squeeze().cpu().numpy()  # 移除batch维度并转为numpy
    
    def preprocess_image_scannetpp(self, img_path):
        """
        预处理 ScanNet++ 单张图像，并生成输出路径
        参数:
            img_path: 输入图像的完整路径（如 /data/lijw/scannetpp/data/5a269ba6fe/dslr/resized_images/000001.jpg）
        返回:
            img_tensor: torch.Tensor, 预处理后的图像张量
        """

        # 读取并预处理图像
        img_depthbranch = cv2.imread(img_path)
        img_depthbranch = cv2.resize(img_depthbranch, (640, 480), interpolation=cv2.INTER_NEAREST)
        img_depthbranch = cv2.cvtColor(img_depthbranch, cv2.COLOR_BGR2RGB) / 255.0

        # 应用 transform
        sample = self.transform_dict({'image': img_depthbranch})
        img_tensor = torch.from_numpy(sample['image']).unsqueeze(0).to(self.device)

        return img_tensor
    
    """
    def predict_depth_scannetpp(self, image_path):
        if not (self.flag_depthbranch and self.flag_depthanything_as_gt):
            return None

        # 预处理
        tensor_image = self.preprocess_image_scannetpp(image_path) #torch.Size([1, 480, 640, 3]) #(480, 640, 3)
        #import pdb;pdb.set_trace()
        # 推理
        with torch.no_grad():
            depth_pred = self.depthanything.infer_image(tensor_image, 480, 640, 480)
        
        return depth_pred.squeeze().cpu().numpy()  # 移除batch维度并转为numpy
    """

    def predict_depth_scannetpp(self, image_path, input_size):
        """
        输入: PIL.Image 或 numpy数组
        返回: 深度图 numpy数组 [H, W]
        """
        if not (self.flag_depthbranch and self.flag_depthanything_as_gt):
            return None

        # 预处理
        tensor_image, (h, w) = self.preprocess_image_sunrgbd(image_path, input_size) #torch.Size([1, 480, 640, 3]) #(480, 640, 3)
        #import pdb;pdb.set_trace()
        # 推理
        with torch.no_grad():
            depth_pred = self.depthanything.infer_image(tensor_image, h, w, input_size)
        
        return depth_pred.squeeze().cpu().numpy()  # 移除batch维度并转为numpy



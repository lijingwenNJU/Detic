#虚拟环境的构建

综合detic + grounded_sam + detectron2
需要的环境包导出到requirement.txt里了，可以参考。

# Scannet数据集的伪标签生成

## 1.数据的准备
   scannet_frames_25k
   Download `scannet_frames_25k.zip` [here](https://github.com/ScanNet/ScanNet).

## 2.生成floor_mask，用于后期伪标签生成

```python

    CUDA_VISIBLE_DEVICES=0 python grounded_sam_scannet2_floor_mask.py --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py --grounded_checkpoint GroundingDINO/pretrained_models/groundingdino_swint_ogc.pth --sam_checkpoint GroundingDINO/pretrained_models/sam_vit_h_4b8939.pth --box_threshold 0.3  --text_threshold 0.25 --device "cuda" 

```

## 3.生成伪标签

```python

    bash scannet_pseudo_make_depthv2.sh

```

    注意其中的几个命令行参数：
    --class_id 生成的伪标签的类别id的确定方式，需要自己定义；
    --custom_vocabulary 为生成的伪标签提供的prompt

# Scannet数据集的GT标签生成


```python

    bash scannet_pseudo_make_depthv2.sh

```

## Sunrgbd 数据集的伪标签生成

## 1.数据的准备 [参见网页](http://rgbd.cs.princeton.edu/data/)

   1.下载初始数据集 sunrgbd
   Download `sunrgbd.zip` [here](https://mmdetection3d.readthedocs.io/zh-cn/stable/advanced_guides/datasets/sunrgbd.html).
   接下来，将 SUNRGBD.zip、SUNRGBDMeta2DBB_v2.mat、SUNRGBDMeta3DBB_v2.mat 和 SUNRGBDtoolbox.zip 移动到 OFFICIAL_SUNRGBD 文件夹，并解压文件。
   下载完成后，数据处理之前的文件目录结构如下, 根目录为./datasets/sunrgbd

   sunrgbd
    ├── README.md
    ├── matlab
    │   ├── extract_rgbd_data_v1.m
    │   ├── extract_rgbd_data_v2.m
    │   ├── extract_split.m
    ├── OFFICIAL_SUNRGBD
    │   ├── SUNRGBD
    │   ├── SUNRGBDMeta2DBB_v2.mat
    │   ├── SUNRGBDMeta3DBB_v2.mat
    │   ├── SUNRGBDtoolbox


    2.提取label和点云，使用matlab,文件在SUNRGBD_RAW
    Extract point clouds and annotations (class, v2 2D -- xmin,ymin,xmax,ymax, and 3D bounding boxes -- centroids, size, 2D heading) by running `extract_split.m`, `extract_rgbd_data_v2.m` and `extract_rgbd_data_v1.m` under the `matlab` folder.

    3.生成训练需要的bbox.npz、pc.npz等数据
    Prepare data by running `python sunrgbd_data.py --gen_v1_data`
    You can also examine and visualize the data with `python sunrgbd_data.py --viz` and use MeshLab to view the generated PLY files at `data_viz_dump`. 

    可视化数据运行：datasets/sunrgbd/vis_sunrgbd_bbox_ply.py



## 2.生成floor_mask，用于后期伪标签生成

```python

    CUDA_VISIBLE_DEVICES=0 python grounded_sam_sunrgbd_floor_mask.py --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py --grounded_checkpoint GroundingDINO/pretrained_models/groundingdino_swint_ogc.pth --sam_checkpoint GroundingDINO/pretrained_models/sam_vit_h_4b8939.pth --box_threshold 0.3  --text_threshold 0.25 --device "cuda" 

```

## 3.生成伪标签

```python

    bash sunrgbd_pseudo_make_depthv2.sh
    
```
    注意其中的几个命令行参数：
    --class_id 生成的伪标签的类别id的确定方式，需要自己定义； 
    ['custom', 'nyu40id'] nyu40id将prompt转换为40类中，custom保持prompt的类别。
    --custom_vocabulary 为生成的伪标签提供的prompt

# SunRGBD数据集的GT标签生成


```python


```


## Scannet++ 数据集的伪标签生成

## 1.数据的准备 [参见网页](http://rgbd.cs.princeton.edu/data/)

   1.下载初始数据集 scannet++
   Downloaded to `/data/lijw/scannetpp/`



## 2.生成floor_mask，用于后期伪标签生成

```python

    CUDA_VISIBLE_DEVICES=0 python grounded_sam_scannetpp_floor_mask.py --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py --grounded_checkpoint GroundingDINO/pretrained_models/groundingdino_swint_ogc.pth --sam_checkpoint GroundingDINO/pretrained_models/sam_vit_h_4b8939.pth --box_threshold 0.3  --text_threshold 0.25 --device "cuda" 

```

## 3.生成伪标签

```python

    bash sunrgbd_pseudo_make_depthv2.sh
    
```
    注意其中的几个命令行参数：
    --class_id 生成的伪标签的类别id的确定方式，需要自己定义； 
    ['custom', 'nyu40id'] nyu40id将prompt转换为40类中，cust
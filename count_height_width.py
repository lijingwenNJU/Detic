import os

from PIL import Image

def get_image_size(image_path):
    """
    获取图像的宽度和高度

    参数:
        image_path (str): 图像文件的路径

    返回:
        tuple: (宽度, 高度)
    """
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            return width, height
    except Exception as e:
        print(f"读取图像失败: {e}")
        return None

sizes = set()
for scene_idx in os.listdir("/data/lijw/scannetpp/data"):
    img_dir = os.path.join("/data/lijw/scannetpp/data", scene_idx, "dslr", "resized_images")
    for img_idx in os.listdir(img_dir):
        img_path = os.path.join(img_dir, img_idx)
        width_height = get_image_size(img_path)
        sizes.add(width_height)
        break
sizes = list(sizes)
print(f"Count of sizes: {len(sizes)}")
print("Sizes:", sizes)
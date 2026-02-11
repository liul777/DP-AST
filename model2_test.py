import torch
from torchvision.transforms.v2 import Compose, ToImage, ToDtype
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_pil_image, to_tensor
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from Tar_train import get_transform, get_model_instance_segmentation
import cv2
import numpy as np
import recognition as rec

image = Image.open('20240924/A1582/CS/c.jpg').convert('RGB')
image = to_tensor(image)
# 获取合适的设备
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
# 将图像移动到相应的设备上
image = image.to(device)
# 获取变换
eval_transform = get_transform(train=False)

# 获取模型
model = get_model_instance_segmentation(2)
model.load_state_dict(torch.load("Model/TARModel2.pth", map_location=device, weights_only=True))
model.to(device)  # 确保模型也在相同的设备上
model.eval()

with torch.no_grad():
    x = eval_transform(image)
    x = x[:3, ...]  # 确保只传递 RGB 部分
    x = x.to(device)  # 确保输入张量也在正确的设备上
    predictions = model([x, ])
    print(predictions)
    pred = predictions[0]
    print(pred)

# 后处理预测结果
image = (255.0 * (image - image.min()) / (image.max() - image.min())).to(torch.uint8)
image = image[:3, ...]
# pred_labels = [f"pedestrian: {score:.3f}" for label, score in zip(pred["labels"], pred["scores"])]
# pred_boxes = pred["boxes"].long()

# 假设 pred 包含模型的预测结果
pred_boxes = pred["boxes"]  # 边界框坐标
pred_scores = pred["scores"]  # 对应的分数

# 设定阈值
threshold = 0.6

# 筛选分数大于阈值的边界框
filtered_indices = (pred_scores > threshold)
print(filtered_indices)
if torch.any(filtered_indices):
    filtered_boxes = pred_boxes[filtered_indices].long()
    pred_labels = pred["labels"]  # 对应的类别标签
    filtered_labels = pred_labels[filtered_indices]
    output_image = draw_bounding_boxes(image, filtered_boxes,  colors="red")
    masks = (pred["masks"] > 0.5).squeeze(1)
    output_image = draw_segmentation_masks(output_image, masks[0], alpha=0.5, colors="blue")
    plt.figure(figsize=(12, 12))
    plt.imshow(output_image.permute(1, 2, 0))
    plt.show()
else:
    print("no target")
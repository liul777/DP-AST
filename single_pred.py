import torch
from torchvision.transforms.functional import to_tensor
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
import cv2
import numpy as np
from Tar_main import get_transform, get_model_instance_segmentation

def maskrcnn_predict(image_path):
    # Load the image
    image = Image.open(image_path).convert('RGB')
    image_tensor = to_tensor(image)

    # Get the appropriate device
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    image_tensor = image_tensor.to(device)

    # Get the transformation
    eval_transform = get_transform(train=False)

    # Load the model
    model = get_model_instance_segmentation(2)
    model.load_state_dict(torch.load("Model/TARModel2.pth", map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    with torch.no_grad():
        x = eval_transform(image_tensor)
        x = x[:3, ...]  # Ensure only RGB part is passed
        x = x.to(device)
        predictions = model([x])
        pred = predictions[0]

    # Post-process the prediction results
    image_tensor = (255.0 * (image_tensor - image_tensor.min()) / (image_tensor.max() - image_tensor.min())).to(torch.uint8)
    image_tensor = image_tensor[:3, ...]

    pred_boxes = pred["boxes"]
    pred_scores = pred["scores"]

    # Set threshold
    threshold = 0.6

    # Filter boxes with scores above the threshold
    filtered_indices = (pred_scores > threshold)
    if torch.any(filtered_indices):
        filtered_boxes = pred_boxes[filtered_indices].long()
        pred_labels = pred["labels"]
        filtered_labels = pred_labels[filtered_indices]
        output_image = draw_bounding_boxes(image_tensor, filtered_boxes, colors="red")
        masks = (pred["masks"] > 0.5).squeeze(1)
        output_image = draw_segmentation_masks(output_image, masks[0], alpha=0.5, colors="blue")
        plt.figure(figsize=(12, 12))
        plt.imshow(output_image.permute(1, 2, 0))
        plt.axis('off')
        plt.show()
    else:
        print("No objects detected with the given threshold.")

# Example usage
maskrcnn_predict('20240924/A1325/CLA/C.jpg')
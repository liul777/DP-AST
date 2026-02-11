import cv2
import numpy as np
from matplotlib import pyplot as plt

def threshold_segmentation(image_path, threshold_value=170):
    # Read the image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Apply Gaussian blur to remove noise
    blurred_image = cv2.GaussianBlur(image, (29, 29), 0)

    # Apply thresholding
    _, segmented_image = cv2.threshold(blurred_image, threshold_value, 255, cv2.THRESH_BINARY)

    # Display the original and segmented images
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title('Original Image')
    plt.imshow(image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title('Segmented Image')
    plt.imshow(segmented_image, cmap='gray')
    plt.axis('off')

    plt.show()

# Example usage
threshold_segmentation('20240924/A999/CLA/C.jpg')
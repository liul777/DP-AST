import cv2
import numpy as np


def load_and_preprocess_image(image_path):
    """加载并预处理图像"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


def apply_edge_detection(gray, method='canny'):
    """应用不同的边缘检测方法"""
    if method == 'sobel':
        grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
        grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        edges = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
    elif method == 'canny':
        edges = cv2.Canny(gray, 25, 80)
    elif method == 'laplacian':
        laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=9)
        edges = cv2.convertScaleAbs(laplacian)
    else:
        raise ValueError("Unsupported edge detection method.")
    return edges


def close_edges(edges):
    """使用形态学闭运算连接接近但未完全连接的边缘"""
    kernel = np.ones((5, 5), np.uint8)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges_closed


def find_and_fill_contours(edges_closed):
    """找到所有轮廓，并对封闭区域进行填充"""
    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(edges_closed)  # 创建与原图大小相同的空白掩膜
    for cnt in contours:
        cv2.drawContours(mask, [cnt], -1, 255, -1)  # 使用白色填充轮廓
    return mask


def resize_image(image, scale_factor=0.1):
    """按比例缩放图像"""
    new_width = int(image.shape[1] * scale_factor)
    new_height = int(image.shape[0] * scale_factor)
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized_image


def main(image_path):
    image, gray = load_and_preprocess_image(image_path)

    methods = ['sobel', 'canny', 'laplacian']
    for method in methods:
        print(f"Processing with {method}...")
        edges = apply_edge_detection(gray.copy(), method=method)
        edges_closed = close_edges(edges)
        mask = find_and_fill_contours(edges_closed)

        # 缩放掩膜图像
        mask_resized = resize_image(mask)

        # 显示结果
        cv2.imshow(f'{method.capitalize()} Mask Resized', mask_resized)

        # 保存缩放后的结果
        cv2.imwrite(f'{method}_mask_resized.png', mask_resized)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 替换为你的图像路径
image_path = '20240924/A1325/CLA/C.jpg'
main(image_path)
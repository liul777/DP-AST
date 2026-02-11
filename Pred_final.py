import csv
import sys

import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image
from scipy.signal import savgol_filter
import torch
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from Tar_main import get_transform, get_model_instance_segmentation


def img_show(name, img):
    cv2.namedWindow(name, 0)
    cv2.resizeWindow(name, 780, 780)
    cv2.imshow(name, img)
    cv2.waitKey(0)
# 使用 PIL 读取图像并转换成 Tensor
def maskrcnn_predict(image_pil):
    image = to_tensor(image_pil)
    # 获取合适的设备
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # 将图像移动到相应的设备上
    image = image.to(device)
    # 获取变换
    eval_transform = get_transform(train=False)

    # 获取模型
    model = get_model_instance_segmentation(2)
    model.load_state_dict(
        torch.load("Model/TARModel2.pth", map_location=device, weights_only=True)
    )
    model.to(device)  # 确保模型也在相同的设备上
    model.eval()

    with torch.no_grad():
        x = eval_transform(image)
        x = x[:3, ...]  # 确保只传递 RGB 部分
        x = x.to(device)  # 确保输入张量也在正确的设备上
        predictions = model([x])
        pred = predictions[0]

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
    filtered_indices = pred_scores > threshold
    print(filtered_indices)
    if torch.any(filtered_indices):
        filtered_boxes = pred_boxes[filtered_indices].long()
        output_image = draw_bounding_boxes(image, filtered_boxes, colors="red")
        masks = (pred["masks"] > 0.5).squeeze(1)
        output_image = draw_segmentation_masks(output_image, masks[0], alpha=0.5, colors="blue")
        plt.figure(figsize=(12, 12))
        plt.imshow(output_image.permute(1, 2, 0))
        plt.show()
        return masks[0]
    else:
        return torch.zeros(1, 1, 1)


def result_output(path):
    # time = input("time:")
    # N = input("number of gradients:")
    image = Image.open(path).convert("RGB")
    mask_c = maskrcnn_predict(image)
    mask_c = mask_c.cpu().numpy()
    mask_c = np.int8(mask_c)
    # multi_channel_mask = np.stack((mask_C,) * 3, axis=-1)
    final_mask = mask_c.astype(np.uint8)
    return final_mask


def fit(data):
    window_length = 5  # 窗口长度，必须是奇数
    polyorder = 2  # 多项式的阶数
    # 应用Savitzky-Golay滤波器
    smoothed_data = savgol_filter(data, window_length, polyorder)
    return smoothed_data


def core_flow(sample_num):
    antibiotics_list = {"AMI": [], "CAT": [], "CEF": [], "CLA": [], "CS": [], "PIP": []}
    gradient_list = {"AMI": [], "CAT": [], "CEF": [], "CLA": [], "CS": [], "PIP": []}
    for anti, value in antibiotics_list.items():
        path = f"20240924/{sample_num}/{anti}/C.jpg"
        control_sum = np.sum(result_output(path))
        if control_sum == 0:
            print("error")
            sys.exit(0)
        else:
            print(control_sum)
        for num in range(7):
            chamber_num = str(num + 1)
            chamber_path = f"20240924/{sample_num}/{anti}/{chamber_num}.jpg"
            chamber_sum = np.sum(result_output(chamber_path))
            value.append(chamber_sum / control_sum)
    # Ensure all lists in the dictionary are of the same length
    max_length = max(len(value) for value in antibiotics_list.values())
    for key in antibiotics_list:
        while len(antibiotics_list[key]) < max_length:
            antibiotics_list[key].append(0)  # Append 0 or any other placeholder value

    # Write to CSV file
    csv_file = f"output_{sample_num}.csv"
    fieldnames = antibiotics_list.keys()
    with open(csv_file, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(max_length):
            row = {key: value[i] for key, value in antibiotics_list.items()}
            writer.writerow(row)

    for anti in antibiotics_list.keys():
        antibiotics_list[anti] = fit(antibiotics_list[anti])
    for anti, value in antibiotics_list.items():
        for i in range(6):
            gradient = round(value[i + 1] - value[i], 2)
            gradient_list[anti].append(gradient)
    print(gradient_list)

    gradient_near = {}
    for anti, value in antibiotics_list.items():
        gradient_near[anti] = 0
        for i in range(6):
            if value[i] < 0.6 and value[i + 1] > 0.6 and i != 0 and i != 5:
                gradient_near[anti] = (
                    gradient_list[anti][i - 1]
                    + gradient_list[anti][i]
                    + gradient_list[anti][i + 1]
                ) / 3
            if value[i] < 0.6 and value[i + 1] > 0.6 and i == 0:
                gradient_near[anti] = (
                    gradient_list[anti][i] + gradient_list[anti][i + 1]
                ) / 2
            if value[i] < 0.6 and value[i + 1] > 0.6 and i == 5:
                gradient_near[anti] = (
                    gradient_list[anti][i] + gradient_list[anti][i - 1]
                ) / 2
    # Write gradient_near to a new CSV file
    gradient_csv_file = f"gradient_near_{sample_num}.csv"
    with open(gradient_csv_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Antibiotic", "Gradient Near"])
        for key, value in gradient_near.items():
            writer.writerow([key, value])

    x_data = np.array([1, 2, 3, 4, 5, 6, 7])
    y_AMI = np.array(antibiotics_list["AMI"]) * 100
    y_CAT = np.array(antibiotics_list["CAT"]) * 100
    y_CEF = np.array(antibiotics_list["CEF"]) * 100
    y_CLA = np.array(antibiotics_list["CLA"]) * 100
    y_CS = np.array(antibiotics_list["CS"]) * 100
    y_PIP = np.array(antibiotics_list["PIP"]) * 100

    colors = {
        "AMI": "blue",
        "CAT": "orange",
        "CEF": "green",
        "CLA": "red",
        "CS": "purple",
        "PIP": "brown",
    }

    # Plot
    plt.plot(x_data, y_AMI, label="AMI", color=colors["AMI"])
    plt.plot(x_data, y_CAT, label="CAT", color=colors["CAT"])
    plt.plot(x_data, y_CEF, label="CEF", color=colors["CEF"])
    plt.plot(x_data, y_CLA, label="CLA", color=colors["CLA"])
    plt.plot(x_data, y_CS, label="CS", color=colors["CS"])
    plt.plot(x_data, y_PIP, label="PIP", color=colors["PIP"])
    plt.legend()
    # Add axis labels
    plt.xlabel(
        "Chamber number",
        fontsize=14,
        fontweight="bold",
        fontdict={"fontname": "Arial"},
    )
    plt.ylabel(
        "Growth percentage (%)",
        fontsize=14,
        fontweight="bold",
        fontdict={"fontname": "Arial"},
    )
    plt.gca().yaxis.set_major_locator(MultipleLocator(50))
    plt.gca().yaxis.set_minor_locator(MultipleLocator(10))
    plt.tick_params(axis="y", which="major", length=6, width=2, labelsize=12)
    plt.tick_params(axis="y", which="minor", length=3, width=2)
    plt.tick_params(axis="x", which="major", length=4, width=2, labelsize=12)
    # Set axis limits
    plt.xlim(1, 7)
    plt.setp(plt.gca().get_yticklabels(), fontweight='bold')
    plt.setp(plt.gca().get_xticklabels(), fontweight='bold')
    # Add horizontal line at y=60
    plt.axhline(y=60, color="gray", linestyle="--", linewidth=2)
    # Make the bounding box thicker
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    plt.show()


    # Extract keys and values
    antibiotics = list(gradient_near.keys())
    gradients = list(gradient_near.values())

    # Create bar chart
    bar_colors = [colors[anti] for anti in antibiotics]
    plt.bar(antibiotics, gradients, color=bar_colors)

    # Label the axes and add a title
    plt.xlabel(
        "Antibiotics",
        fontsize=14,
        fontweight="bold",
        fontdict={"fontname": "Arial"},
    )
    plt.ylabel(
        "Slope rate (a.u.)",
        fontsize=14,
        fontweight="bold",
        fontdict={"fontname": "Arial"},
    )
    plt.tick_params(axis="y", which="major", length=4, width=2, labelsize=12)
    plt.tick_params(axis="y", which="minor", length=2, width=2)
    plt.tick_params(axis="x", which="major", length=4, width=2, labelsize=12)
    plt.setp(plt.gca().get_yticklabels(), fontweight='bold')
    plt.setp(plt.gca().get_xticklabels(), fontweight='bold')
    # Make the bounding box thicker
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    plt.show()
    return gradient_near["AMI"]


def main():
    # Sample_nums = ['A948', 'A999', 'A1000', 'A1325', 'A1361', 'A1582', 'A2849', 'A3221']
    # AMI_gradient = []
    # for sample_num in Sample_nums:
    #     AMI_gradient.append(core_flow(sample_num))
    # # Plotting the bar chart for AMI_gradient
    # x_data = np.arange(1, 9)  # x-axis from 1 to 8
    # y_data = AMI_gradient
    #
    # plt.bar(x_data, y_data, color='blue')
    #
    # # Label the axes and add a title
    # plt.xlabel('Sample Number', fontsize=14, fontweight='bold', fontdict={'fontname': 'Arial'})
    # plt.ylabel('Slope rate (a.u.)', fontsize=14, fontweight='bold', fontdict={'fontname': 'Arial'})
    # plt.title('AMI Gradient for Different Samples', fontsize=16, fontweight='bold', fontdict={'fontname': 'Arial'})
    #
    # # Modify tick parameters
    # plt.tick_params(axis='both', which='major', labelsize=12, width=2)
    # # Make the bounding box thicker
    # ax = plt.gca()
    # for spine in ax.spines.values():
    #     spine.set_linewidth(2)
    # # Show the plot
    # plt.show()
    core_flow("A1325")


if __name__ == "__main__":
    main()

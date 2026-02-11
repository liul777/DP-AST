from typing import Any
import matplotlib.pyplot as plt
import cv2
import numpy as np


#可视化
def img_show(name, img):
    cv2.namedWindow(name, 0)
    cv2.resizeWindow(name, 567, 780)
    cv2.imshow(name, img)
    cv2.waitKey(0)


def single_output(img):
    #截取背景，将背景信号拉到一致
    img_back = img[780:1560, 0:1135]
    back_gray = cv2.cvtColor(img_back, cv2.COLOR_BGR2GRAY)
    mean = cv2.mean(back_gray)
    k = 160/mean[0]
    print(k)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    adjusted = cv2.convertScaleAbs(img_gray, 1.5, k)
    #模糊处理
    img_blur = cv2.GaussianBlur(adjusted, (5, 5), 0)
    # filter target area
    lower_white = 225 # 阈值下界
    higher_white = 255 # 阈值上界
    mask_white = cv2.inRange(img_blur, lower_white,  higher_white)
    # 形态学去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, kernel, iterations=3)
    print(mask_white)
    # 轮廓检测，找出线条的轮廓
    draw_cnt = img.copy()
    cnts = cv2.findContours(mask_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(draw_cnt, cnts, -1, (0, 255, 0), 2)
    img_show('draw_cnt', draw_cnt)
    return np.sum(mask_white)


def plot_line(x,y):
    plt.plot(x, y, 'b*-', alpha=0.5, linewidth=2)  # 'bo-'表示蓝色实线，数据点实心原点标注
    # plot中参数的含义分别是横轴值，纵轴值，线的形状（'s'方块,'o'实心圆点，'*'五角星 ...，颜色，透明度,线的宽度和标签 ，
    # plt.legend()  # 显示上面的label
    plt.xlabel('Chamber')
    plt.ylabel('Growth percentage (%)')
    plt.show()







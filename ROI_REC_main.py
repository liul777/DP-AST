import preprocess as pre
import recognition as rec
import cv2


def multi_output(n, t, s):
    conc = 0
    for i in range(int(n)):
        conc = conc + 1
        img_name = "{0}-{1}.tif".format(str(conc), str(t))
        path = "{}H/{}".format(t, img_name)
        img = cv2.imread(path)
        scales = [3, 5, 9]
        b_gray, g_gray, r_gray = cv2.split(img)
        b_gray = pre.MSR(b_gray, scales)
        g_gray = pre.MSR(g_gray, scales)
        r_gray = pre.MSR(r_gray, scales)
        img_after = cv2.merge([b_gray, g_gray, r_gray])
        s.append(rec.single_output(img_after))
def main():
    time = input("time:")
    N = input("number of gradients:")
    Sum = []
    path = "{0}H/C-{0}.tif".format(time)
    print(path)
    scales = [3, 5, 9]
    src_img = cv2.imread(path)
    b_gray, g_gray, r_gray = cv2.split(src_img)
    b_gray = pre.MSR(b_gray, scales)
    g_gray = pre.MSR(g_gray, scales)
    r_gray = pre.MSR(r_gray, scales)
    control = cv2.merge([b_gray, g_gray, r_gray])
    control_result = rec.single_output(control)
    multi_output(N, time, Sum)
    print("Control:{}".format(control_result))
    print("Test:{}".format(Sum))
    Sum = Sum / control_result
    print(Sum)
    x_axis_data = [1, 2, 3, 4, 5, 6, 7]
    rec.plot_line(x_axis_data, Sum)
if __name__ == '__main__':
    main()
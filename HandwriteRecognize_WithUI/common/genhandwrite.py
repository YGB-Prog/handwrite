"""
从手写视频转换为手写轨迹，每个手写视频对应一个手写轨迹图片


基于肤色，提取视频中每一帧的富肤色区域，根据区域确定手的位置，找出肤色区域的重心，将其视为该帧中
手的位置，根据每一个视频中所有帧的重心点生成该视频的手写轨迹图片，规格为50*50
"""
# from sklearn.externals import joblib
import joblib
import cv2
import numpy as np
from math import *
from scipy import interpolate
from skimage import feature

step = 3


def opticalFlowLines(flow, min_dist=30):
    '''
    :param flow: 光流图,type(flow) == <class 'numpy.ndarray'>
    :return: 位移大于指定值的点的坐标,以及运动框的左下角以及右上角的点的坐标，如果运动框超出边界则max_x和max_y为-1
    '''
    if type(flow).__name__ != 'ndarray':
        raise ("flow 的类型必须是 ndarray !")
        return

    h, w = flow.shape[0:2]
    # 形成采样点的坐标
    y, x = np.mgrid[step / 2:h:step, step / 2:w:step].reshape(2, -1).astype(int)
    # 对光流图进行采样
    fx, fy = flow[y, x].T
    # x形成直线的坐标
    lines = np.vstack([x, y, x + fx, y + fy]).T.reshape(-1, 2, 2)
    # print('lines.shape:',lines.shape)
    lines = np.int32(lines)

    line = []
    for idx in range(0, len(lines), 1):
        if ((lines[idx][0][0] - lines[idx][1][0]) ** 2 + (lines[idx][0][1] - lines[idx][1][1]) ** 2) > min_dist:
            line.append(lines[idx])

    min_x = 10000
    min_y = 10000
    max_x = -1
    max_y = -1
    if line != []:
        tmp = np.array(line).reshape((-1, 2))
        min_x = min([tmp[i][0] for i in range(len(tmp))])
        max_x = max([tmp[i][0] for i in range(len(tmp))])
        min_y = min([tmp[i][1] for i in range(len(tmp))])
        max_y = max([tmp[i][1] for i in range(len(tmp))])

    min_x, min_y, max_x, max_y = max(0, min_x), max(min_y, 0), min(max_x, w), min(h, max_y)

    return line, (min_x, min_y), (max_x, max_y)


def getBraycenterOfContour(frame, contours, color=(255, 0, 0), offset=(0, 0)):
    '''
    在图片中画出各个轮廓的重心，会直接在frame上画出重心，会修改图片
    :param frame: 检测出轮廓的原始图片
    :param contours: 需要画出重心的轮廓
    :param color:重心点的颜色
    :return:返回在画图像中所有画出的重心点的坐标组成的列表
    '''
    if frame is None:
        return

    braycenter_list = []
    for c in contours:
        if cv2.contourArea(c) > 25000:
            (x, y, w, h) = cv2.boundingRect(c)
            # cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            # 计算原始图中包含轮廓的矩形区域中的皮肤轮廓的重心
            braycenter = getSkinBarycenterPos(frame=frame[y:y + w, x:x + w])
            if braycenter[0] == -1 and braycenter[1] == -1:
                # 未得到重心
                continue
            braycenter = (braycenter[0] + x, braycenter[1] + y)
            braycenter_list.append((braycenter[0] + offset[0], braycenter[1] + offset[1]))
            cv2.circle(frame, braycenter, 4, color, 2, 2)
            # 是否只画一个点,如果只画一个点，画完就break
            break
    return braycenter_list


def contourAreaBetween(contours, min=10000, max=25000):
    '''
    在一组轮廓中找到面积大于等于某个值的轮廓
    :param contours: 通过cv2.findContours函数找到的轮廓
    :param threshold: 轮廓面积的分界值，大于等于该值的轮廓返回，否则不返回
    :return: 所有面积大于等于阈值的轮廓的列表；若无满足的则返回空列表
    '''
    contours_list = []
    for c in contours:
        if max >= cv2.contourArea(c) >= min:
            contours_list.append(c)
            # (x, y, w, h) = cv2.boundingRect(c)
            # cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return contours_list


def skinExtract(frame):
    '''
    用于从图像中提取出人的皮肤
    :param frame:
    :return:
    '''
    if frame is None:
        return None
    # 用于存储各个通达的图像
    # 用于保存肌肤
    skin_area = np.zeros(frame.shape[0:2], np.uint8)
    # 用于保存YCbCr颜色空间的图像
    # 转换为YCrCb颜色空间
    # 注意！！！要先把BGR颜色空间的图片转化为RGB颜色空间，不然后期的通道分离并不是以Y-Cr-Cb的顺序分离的
    YCbCr = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    # 将多通道图像分离为多个单通道图像，并存放在列表中,顺序是Y-Cb-Cr
    planes = cv2.split(YCbCr);

    # 人的皮肤颜色在YCbCr色度空间的分布范围: 100 <= Cb <= 127, 138 <= Cr <= 170
    for i in range(planes[0].shape[0]):
        for j in range(planes[0].shape[1]):
            if 100 <= planes[1][i][j] <= 127 and 138 <= planes[2][i][j] <= 170:
                skin_area[i][j] = 255
            else:
                skin_area[i][j] = 0

    kernel = np.ones((5, 5), np.uint8)
    # 膨胀和腐蚀，膨胀可以填补凹洞（将裂缝桥接），腐蚀可以消除细的凸起（“斑点”噪声）
    skin_area = cv2.dilate(skin_area, kernel);
    skin_area = cv2.erode(skin_area, kernel)

    return skin_area


def mirroImage(image):
    '''
    对图图片进行镜面对称
    :param image: 需要镜像对称的图片
    :return: 返回一个新的图片temp，该图片时image的镜像对称图片
    '''
    if image is None:
        return None
    col = image.shape[1]

    temp = np.zeros(image.shape, dtype=np.uint8)

    for i in range(int(col / 1)):
        temp[:, col - 1 - i] = image[:, i]

    return temp


# 旋转angle角度，缺失背景白色（255, 255, 255）填充
def rotate_bound_white_bg(image, angle):
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    # -angle位置参数为角度参数负值表示顺时针旋转; 1.0位置参数scale是调整尺寸比例（图像缩放参数），建议0.75
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    # borderValue 缺失背景填充色彩，此处为白色，可自定义
    return cv2.warpAffine(image, M, (nW, nH), borderValue=(255, 255, 255))


# 去除黑边的操作
crop_image = lambda img, x0, y0, w, h: img[x0:x0 + w, y0 + h]  # 定义裁切函数，后续裁切黑边使用


def rover_img(img, center, angle, dst=None):
    """
    对一个图像在指定的中心进行旋转
    :param img: 需要旋转的图像
    :param center: 旋转中心
    :param angle: 旋转的角度，顺时针为负角度
    :return: 旋转后的图像
    """
    size = img.shape[0:2]
    M = cv2.getRotationMatrix2D(center, angle, 1)
    dst = cv2.warpAffine(src=img, M=M, dsize=size, dst=dst, borderMode=cv2.INTER_AREA)

    return dst


def getSkinBarycenterPos(frame):
    '''
    传入一张包含黄种人的皮肤的图片，计算出重心位置
    :param frame:
    :return:
    '''
    if frame is None:
        return None
    skinArea = skinExtract(frame)

    # 寻找轮廓
    # image, contours, hierarchy = cv2.findContours(skinArea, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours, hierarchy = cv2.findContours(skinArea, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    # 找出最大轮廓的下标
    index = maxContour(contours)

    moment = cv2.moments(skinArea)
    # 计算重心
    if moment['m00'] <= 0.0:
        return (-1, -1)

    barycenter = (int(moment['m10'] / moment['m00']), int(moment['m01'] / moment['m00']))

    # cv2.drawContours(frame, contours, index, (0, 255, 0), 2, 2, hierarchy)
    # contours[index]是一个三维数组，三个维度分别是：轮廓的点数、点的x坐标、点的y坐标

    for point in contours[index]:
        frame[point[0][1], point[0][0]] = (0, 0, 255)

    return barycenter


def maxContour(contours):
    '''
    :param contours: 通过findContours函数找到的轮廓
    :return:最大轮廓的下标
    '''
    index = -1
    max_area = 0
    # 找出面积最大的轮廓的下标
    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        if area > max_area:
            max_area = area
            index = i

    return index


def minRectOfPoints(points):
    x_max = -1
    y_max = -1
    x_min = 10000
    y_min = 10000

    for point in points:
        if point[0] > x_max:
            x_max = point[0]
        if point[1] > y_max:
            y_max = point[1]
        if point[0] < x_min:
            x_min = point[0]
        if point[1] < y_min:
            y_min = point[1]

    return ((x_min, y_min), (x_max, y_max))


def fact(n):
    if n < 0:
        raise ("n can't be negative")
    if n <= 1:
        return 1
    else:
        return fact(n - 1) * n


def besrnstein(n, i, t):
    return (fact(n) / (fact(i) * fact(n - i))) * pow(t, i) * pow(1 - t, n - i)


def get_bezier_points(ctl_points):
    """
    传入控制点并生成控制点对应的贝塞尔曲线上的点的坐标
    :param ctl_points: 输入的控制点
    :return: 贝塞尔曲线上的点
    """
    # 修改代码，适应版本
    # ctl_points = np.resize(ctl_points, (1, -1))[0]
    # 1. 空数据防护：避免传入空列表导致后续计算报错
    if not ctl_points:
        return []
    # 2. 转NumPy数组 + 展平，替代原np.resize(..., (1,-1))，避免维度错误
    ctl_points_np = np.array(ctl_points, dtype=np.float32).flatten()
    # 3. 保证坐标成对（x/y），避免奇数长度导致分割错误
    if len(ctl_points_np) % 2 != 0:
        ctl_points_np = np.append(ctl_points_np, 0.0)
    # 4. 替换原resize行（保持变量名不变，不影响后续逻辑）
    ctl_points = ctl_points_np

    n = int(len(ctl_points) / 2)
    points_x = [ctl_points[i] for i in range(0, len(ctl_points), 2)]
    points_y = [ctl_points[i] for i in range(1, len(ctl_points), 2)]

    t = 0.0
    step = 0.001
    new_points = []

    while t <= 1:
        new_x = 0
        new_y = 0
        for i in range(n):
            btn = besrnstein(n - 1, i, t)
            new_x += points_x[i] * btn
            new_y += points_y[i] * btn
        t += step
        new_points.append((int(new_x), int(new_y)))

    return new_points


def get_B_spline_points(ctl_points):
    # 三次b样条曲线

    ctl_points = np.resize(ctl_points, (1, -1))[0]
    x = [ctl_points[i] for i in range(0, len(ctl_points), 2)]
    y = [ctl_points[i] for i in range(1, len(ctl_points), 2)]

    l = len(x)

    t = np.linspace(0, 1, l - 2, endpoint=True)
    t = np.append([0, 0, 0], t)
    t = np.append(t, [1, 1, 1])

    tck = [t, [x, y], 3]
    u3 = np.linspace(0, 1, (max(l * 2, 70)), endpoint=True)
    out = interpolate.splev(u3, tck)
    out = [(int(out[0][i]), int(out[1][i])) for i in range(len(out[0]))]

    return out


def maxContour(contours):
    '''

    :param contours: 通过findContours函数找到的轮廓
    :return:最大轮廓的下标
    '''
    index = -1
    max_area = 0
    # 找出面积最大的轮廓的下标
    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        if area > max_area:
            max_area = area
            index = i

    return index


def linkPointsWithLine(points, image, color=(255, 255, 255), method="bezier"):
    '''
    将一串点按照顺序用直线连接起来
    :param points: 需要连接的点
    :param image: 绘制点的连接的图像
    :param method: 使用何种方法将点连接，默认为贝塞尔曲线，还可以为B样条曲线，参数分别为 bezier, bspline
    :return: 无
    '''
    start = None
    if method == "bspline":
        points = get_B_spline_points(points)
        pass
    else:
        # 获取贝塞尔曲线上的点
        points = get_bezier_points(points)
    for point in points:
        if start is None:
            start = point  # (int(start[1]), int(start[0])), (int(point[1]), int(point[0])),
        cv2.line(image, start, point, color, 2, cv2.LINE_8)
        start = point


def minRectOfContour(contour):
    # 计算包含轮廓的最小矩形
    # 坐标系为屏幕坐标系
    if contour.shape.__len__() != 2:
        pass
    if contour.shape.__len__() == 3 and contour.shape[1] == 1 and contour.shape[2] == 2:
        temp = np.ndarray((contour.shape[0], 2), np.uint8)
        for idx, point in enumerate(contour):
            temp[idx] = point[0]
    else:
        return ((), ())

    x_max = -1
    y_max = -1
    x_min = 10000
    y_min = 10000

    for point in temp:
        if point[0] > x_max:
            x_max = point[0]
        if point[1] > y_max:
            y_max = point[1]
        if point[0] < x_min:
            x_min = point[0]
        if point[1] < y_min:
            y_min = point[1]

    return ((x_min, y_min), (x_max, y_max))


def format_points(points, old_size, new_size=(200, 200)):
    """
    将点的位置调整到某个范围内
    :param points: 要调整的点集
    :param old_size: 点集所在窗口的大小(w,h)
    :param new_size: 要将点集调整到的新的窗口的大小(w,h)
    :return: 返回调整后的点集在新的窗口中的坐标
    """
    propotion_w = new_size[0] / old_size[0]
    propotion_h = new_size[1] / old_size[1]
    new_points = []
    for pnt in points:
        new_points.append((int(pnt[0] * propotion_w), int(pnt[1] * propotion_h)))

    return new_points
    pass


def drawPoints(srcimg, dstimg, points, color=(255, 0, 0)):
    if srcimg is None:
        raise ('srcimg is None')
    if dstimg is None:
        dstimg = np.array(srcimg, np.uint8)

    for point in points:
        cv2.circle(dstimg, point, 2, color, 2)

    return dstimg


def get_frames(video_path: "str", fx=None, fy=None, dsize=None) -> list:
    '''
    从指定地址读取视频，并抽取视频中所有的帧放在列表里并返回
    :param video_path: 视频地址
    :return: 包含视频所有帧的列表
    '''
    video = cv2.VideoCapture(video_path)
    frame_list = []
    while True:
        try:
            grabbed, frame = video.read()
            if not grabbed:
                break

            if fx != None and fy != None:
                frame = cv2.resize(frame, (0, 0), dst=frame, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
            elif dsize is not None:
                frame = cv2.resize(frame, dsize, frame, interpolation=cv2.INTER_AREA)
            frame_list.append(frame)
        except Exception as e:
            raise Exception(str(e))

    return frame_list


def generate_onehandwrite_opt_skin(video, size=(200, 200), method="besizer"):
    cam = cv2.VideoCapture(video)
    # 对原视频进行缩小，变为原来的0.6
    old_size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH) * 0.5),
                int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.5))
    w, h = old_size

    prevgray = None
    count = 1

    centers = []
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.resize(frame, old_size, interpolation=cv2.INTER_AREA)

        # 对帧进行镜像操作
        frame = mirroImage(frame)

        # 平衡光线的变化
        frame = np.floor(np.power(frame / 255.0, 2.2) * 255)
        frame = frame.astype(np.uint8)
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prevgray is None:
            prevgray = frame_gray
            pose = np.zeros(prevgray.shape, dtype=np.uint8)
            continue

        if count % 1 == 0:
            flow = cv2.calcOpticalFlowFarneback(prevgray, frame_gray,
                                                None, 0.5, 3, 16,
                                                4, 4, 1.2, 0)

            prevgray = frame_gray

            # 调用函数求光流
            line, (min_x, min_y), (max_x, max_y) = opticalFlowLines(flow)

            if max_x > 0 and max_y > 0 and min_y != max_y and min_x != max_x:
                pnt = getSkinBarycenterPos(frame[min_y:max_y, min_x:max_x])
                x, y = pnt
                centers.append((x + min_x, y + min_y))
            cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (0, 255, 0))

            cv2.imshow('frame', frame)
            cv2.waitKey(10)

        count += 1

    pose = np.zeros(size, dtype=np.uint8)
    centers = format_points(centers, old_size, size)

    linkPointsWithLine(centers, pose, method=method)
    pose = 255 - pose

    return pose


class LocalBinaryPattern:
    """
    lbp特征提取器
    """

    def __init__(self, numpoints, radius):
        self.numpoints = numpoints
        self.radius = radius

    def describe(self, image, eps=1e-7):
        # 采用整体的lbp
        lbp = feature.local_binary_pattern(image=image, P=self.numpoints,
                                           R=self.radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(),
                               bins=np.arange(0, self.numpoints + 3),
                               range=(0, self.numpoints + 2))

        hist = hist.astype('float')
        hist /= (hist.sum() + eps)

        return hist

    # 对图像进行分割
    def get_cell(self, image, row=4, col=4):
        h, w = image.shape[0], image.shape[1]
        hcell = int(h / row)  # 每一个cell的高度
        wcell = int(w / col)  # 每一个cell的宽度
        cells = np.zeros((row * col, hcell, wcell))
        index = 0
        for i in range(row):
            for j in range(col):
                cells[index, :, :] = image[i * hcell:(i + 1) * hcell, j * wcell:(j + 1) * wcell]
                index += 1
        return cells


def restore_classfier(model_path: "str"):
    '''
    恢复svm模型
    :param model_path: 模型文件的路径
    :return:
    '''
    try:
        classfier = joblib.load(model_path)
        return classfier
    except Exception as e:
        raise e

"""
从手写视频转换为手写轨迹，每个手写视频对应一个手写轨迹图片


基于肤色，提取视频中每一帧的富肤色区域，根据区域确定手的位置，找出肤色区域的重心，将其视为该帧中
手的位置，根据每一个视频中所有帧的重心点生成该视频的手写轨迹图片，规格为50*50



"""
from PIL import Image
import cv2
import numpy as np
from common.dataset import get_video_dataset,get_handwrite_dataset,HANDWRITE_BASE_DIR
from motion_track.opticalflow import opticalFlowLines
import os
import time
from math import *
from scipy import interpolate

def skinExtract(frame):
    '''
    用于从图像中提取出人的皮肤
    :param frame:
    :return:
    '''
    if frame is None:
        return None
    #用于存储各个通达的图像
    planes = []
    #用于保存肌肤
    skin_area = np.zeros(frame.shape[0:2],np.uint8)
    #用于保存YCbCr颜色空间的图像
    YCbCr = None
    #转换为YCrCb颜色空间
    #注意！！！要先把BGR颜色空间的图片转化为RGB颜色空间，不然后期的通道分离并不是以Y-Cr-Cb的顺序分离的
    YCbCr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    YCbCr = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    #cv2.imshow('YCbCr',YCbCr)
    #cv2.waitKey(0)
    #将多通道图像分离为多个单通道图像，并存放在列表中,顺序是Y-Cb-Cr
    planes = cv2.split(YCbCr);

    '''cv2.imshow('Y',planes[0])
    cv2.imshow('Cb',planes[1])
    cv2.imshow('Cr',planes[2])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    '''
    #人的皮肤颜色在YCbCr色度空间的分布范围: 100 <= Cb <= 127, 138 <= Cr <= 170
    for i in range(planes[0].shape[0] ):
        for j in range( planes[0].shape[1]):
            if 100 <= planes[1][i][j] <= 127 and 138 <= planes[2][i][j] <= 170:
                skin_area[i][j] = 255
            else:
                skin_area[i][j] = 0

    kernel = np.ones((5,5),np.uint8)
    # 膨胀和腐蚀，膨胀可以填补凹洞（将裂缝桥接），腐蚀可以消除细的凸起（“斑点”噪声）
    skin_area = cv2.dilate(skin_area, kernel );
    skin_area = cv2.erode(skin_area, kernel )

    return skin_area

def mirroImage(image):
    '''
    对图图片进行镜面对称
    :param image: 需要镜像对称的图片
    :return: 返回一个新的图片temp，该图片时image的镜像对称图片
    '''
    if image is None:
        return None
    rows = image.shape[0]
    col = image.shape[1]

    temp = np.zeros(image.shape,dtype=np.uint8)

    for i in range(int(col/1)):
        #image[:,i],image[:,col-1-i] = image[:,col-1-i],image[:,i]
        temp[:,col-1-i] = image[:,i]


    return temp

# 旋转angle角度，缺失背景白色（255, 255, 255）填充
def rotate_bound_white_bg(image, angle):
    # grab the dimensions of the image and then determine the
    # center
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    # grab the rotation matrix (applying the negative of the
    # angle to rotate clockwise), then grab the sine and cosine
    # (i.e., the rotation components of the matrix)
    # -angle位置参数为角度参数负值表示顺时针旋转; 1.0位置参数scale是调整尺寸比例（图像缩放参数），建议0.75
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    # compute the new bounding dimensions of the image
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    # adjust the rotation matrix to take into account translation
    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    # perform the actual rotation and return the image
    # borderValue 缺失背景填充色彩，此处为白色，可自定义
    return cv2.warpAffine(image, M, (nW, nH), borderValue=(255, 255, 255))
    # borderValue 缺省，默认是黑色（0, 0 , 0）
    # return cv2.warpAffine(image, M, (nW, nH))

# 去除黑边的操作
crop_image = lambda img, x0, y0, w, h: img[x0:x0+w, y0+h]  # 定义裁切函数，后续裁切黑边使用
def rover_img(img, center, angle,dst=None):
    """
    对一个图像在指定的中心进行旋转
    :param img: 需要旋转的图像
    :param center: 旋转中心
    :param angle: 旋转的角度，顺时针为负角度
    :return: 旋转后的图像
    """
    size = img.shape[0:2]
    M = cv2.getRotationMatrix2D(center=center, angle=angle, scale=1)
    dst = cv2.warpAffine(src=img, M=M, dsize=size, dst=dst, borderMode=cv2.INTER_AREA)
    """
    crop = True
    w,h = size
    if crop:
        # 裁剪角度的等效周期是180°
        angle_crop = angle % 180
        if angle > 90:
            angle_crop = 180 - angle_crop
        # 转化角度为弧度
        theta = angle_crop * np.pi / 180
        # 计算高宽比
        hw_ratio = float(h) / float(w)
        # 计算裁剪边长系数的分子项
        tan_theta = np.tan(theta)
        numerator = np.cos(theta) + np.sin(theta) * np.tan(theta)

        # 计算分母中和高宽比相关的项
        r = hw_ratio if h > w else 1 / hw_ratio
        # 计算分母项
        denominator = r * tan_theta + 1
        # 最终的边长系数
        crop_mult = numerator / denominator

        # 得到裁剪区域
        w_crop = int(crop_mult * w)
        h_crop = int(crop_mult * h)
        x0 = int((w - w_crop) / 2)
        y0 = int((h - h_crop) / 2)

        img_rotated = crop_image(dst, x0, y0, w_crop, h_crop)

    """
    #cv2.imshow("ro",img)
    #cv2.waitKey(0)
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
    image, contours, hierarchy = cv2.findContours(skinArea, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    # 找出最大轮廓的下标
    index = maxContour(contours)

    moment = cv2.moments(skinArea)
    # 计算重心
    if moment['m00'] <= 0.0:
        return (-1, -1)

    barycenter = (int(moment['m10'] / moment['m00']), int(moment['m01'] / moment['m00']))

    cv2.drawContours(frame, contours, index, (0, 255, 0), 2, 2, hierarchy)
    # contours[index]是一个三维数组，三个维度分别是：轮廓的点数、点的x坐标、点的y坐标

    rect = minRectOfContour(contours[index])

    for point in contours[index]:
        frame[point[0][1], point[0][0]] = (0, 0, 255)

    cv2.rectangle(frame, rect[0], rect[1], (0, 0, 255), 1, cv2.LINE_8)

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
        # print('contours[',index,']:',point)
        # print(point)
        if point[0] > x_max:
            x_max = point[0]
        if point[1] > y_max:
            y_max = point[1]
        if point[0] < x_min:
            x_min = point[0]
        if point[1] < y_min:
            y_min = point[1]

    return ((x_min, y_min), (x_max, y_max))

def fact( n):
    if n < 0:
        raise("n can't be negative")
    if n <= 1:
        return 1
    else:
        return fact(n-1)*n

def besrnstein(n, i, t):
    return ( fact(n) / ( fact(i) * fact(n-i) ) ) * pow(t, i) * pow(1-t, n-i)

def get_bezier_points(ctl_points):
    """
    传入控制点并生成控制点对应的贝塞尔曲线上的点的坐标
    :param ctl_points: 输入的控制点
    :return: 贝塞尔曲线上的点
    """
    ctl_points = np.resize(ctl_points,(1,-1))[0]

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
        new_points.append( (int(new_x), int(new_y)) )

    return new_points

def get_B_spline_points(ctl_points):
    # 三次b样条曲线

    ctl_points = np.resize(ctl_points, (1, -1))[0]
    #print(ctl_points)
    x = [ctl_points[i] for i in range(0, len(ctl_points), 2)]
    y = [ctl_points[i] for i in range(1, len(ctl_points), 2)]

    l = len(x)

    t = np.linspace(0, 1, l - 2, endpoint=True)
    t = np.append([0, 0, 0], t)
    t = np.append(t, [1, 1, 1])

    tck = [t, [x, y], 3]
    u3 = np.linspace(0, 1, (max(l * 2, 70)), endpoint=True)
    out = interpolate.splev(u3, tck)
    out = [(int(out[0][i]), int(out[1][i])) for i in range(len( out[0]))]

    return out

def linkPointsWithLine(points, image, color=(255,255,255), method="bezier"):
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
        #获取贝塞尔曲线上的点
        points = get_bezier_points(points)
    for point in points:
        if start is None:
            start = point  # (int(start[1]), int(start[0])), (int(point[1]), int(point[0])),
        cv2.line(image, start, point, color, 5, cv2.LINE_8)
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
        # print('contours[',index,']:',point)
        # print(point)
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
    propotion_w = new_size[0]/old_size[0]
    propotion_h = new_size[1]/old_size[1]
    new_points = []
    for pnt in points:
        new_points.append( (int(pnt[0]*propotion_w), int(pnt[1]*propotion_h)) )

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

def get_frames(video_path:"str")->list:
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
            frame_list.append(frame)
        except Exception as e:
            raise Exception(str(e))

    return frame_list

def generate_onehandwrite_skin(video, size=(200,200)):
    """
    传入一个手写视频的路径，返回该视频的手写轨迹图片
    :param video: 手写视频的路径
    :param size: 期望的手写轨迹的图片的大小
    :return: 返回手写轨迹图片
    """
    allframes = get_frames(video)
    all_centers = []
    shape = allframes[0].shape[0:2]
    old_size = (int(shape[0]*0.4), int(shape[1]*0.4) )
    for frame in allframes:
        frame = cv2.resize(frame,old_size,interpolation=cv2.INTER_AREA)
        center = getSkinBarycenterPos(frame)
        all_centers.append(center)

    pose = np.zeros(size, np.uint8)
    centers = format_points(all_centers, old_size, size)
    linkPointsWithLine(centers, pose)
    pose = 255 - pose
    return pose

def generate_onehandwrite_optical(video, size=(200,200)):
    """
    传入一个视频，根据光流法获得运动目标的运动轨迹
    :param video_path: 视频的地址
    :param size: 期望的运动轨迹的图片的大小
    :return: 运动目标的运动轨迹形成的图片
    """
    cam = cv2.VideoCapture(video)
    # 对原视频进行缩小，变为原来的0.6
    old_size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH) * 0.3),
            int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.3))
    w,h = old_size
    es = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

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
            #pose = np.zeros(prevgray.shape, dtype=np.uint8)
            continue

        if count%1 == 0:
            #每隔1帧计算一次光流
            flow = cv2.calcOpticalFlowFarneback(prevgray, frame_gray,
                                                None, 0.5, 3, 16,
                                                4, 4, 1.2, 0)

            prevgray = frame_gray

            # 调用函数求光流
            line, (min_x, min_y), (max_x, max_y) = opticalFlowLines(flow)
            # tmp_pose用于显示每一帧中的运动对象
            tmp_pose = np.zeros((h, w), dtype=np.uint8)
            #在视频帧中标记处运动框
            #cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (0, 255, 0))
            cv2.polylines(tmp_pose, line, 0, (255, 255, 255))
            tmp_pose = cv2.dilate(tmp_pose, es)

            #找到运动区域的重心
            image, contours, hierarchy = cv2.findContours(tmp_pose, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            idx = maxContour(contours)
            if idx >= 0:
                #在视频帧中画出轮廓
                #cv2.drawContours(frame, contours, idx, (0, 0, 255))
                try:
                    cv2.drawContours(tmp_pose, contours, idx, (255, 255, 255), cv2.FILLED)
                    moment = cv2.moments(tmp_pose)
                    center = (int(moment['m10'] / moment['m00']), int(moment['m01'] / moment['m00']))
                    #在临时的图中显示运动区域的重心
                    #cv2.circle(tmp_pose, center, 2, (0, 0, 0), 3)
                    centers.append(center)
                except Exception as e:
                    print(e)
                    pass
            #在视频帧中标出运动区域，并显示
            cv2.polylines(frame, line, 0, (0, 0, 255))
            cv2.imshow('tmp_pose', tmp_pose)
            cv2.imshow('frame', frame)
            cv2.waitKey(0)


        count += 1

    pose = np.zeros(size, dtype=np.uint8)
    centers = format_points(centers, old_size, (int(size[0]*1.), int(size[1]*1.)))
    linkPointsWithLine(centers, pose)
    pose = 255 - pose

    h,w = pose.shape[0:2]
    pose = rover_img(pose, (h//2, w//2), -90)
    cv2.circle(pose, (w//2, h//2), 3, (0,255,0), 3)
    cv2.imshow("before transform", pose)
    cv2.waitKey(0)


    (min_x, min_y),(max_x,max_y) = minRectOfPoints(centers)
    pose_center = ((min_x + max_x) // 2, (min_y + max_y) // 2)
    cv2.circle(pose, pose_center, 3, (0, 255, 0), 3)

    h,w = pose.shape[0:2]
    M = np.float32([[1,0,w//2-pose_center[0] ], [0,1,h//2-pose_center[1] ] ])
    cv2.warpAffine(pose, M, dsize=(h,w), dst=pose, borderValue=(255,255,255) )

    return pose

def generate_onehandwrite_opt_skin(video, size=(200,200), method="besizer"):
    cam = cv2.VideoCapture(video)
    # 对原视频进行缩小，变为原来的0.6
    old_size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH) * 0.3),
            int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.3))
    w,h = old_size


    prevgray = None
    count = 1

    centers = []
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.resize(frame, (0, 0), fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)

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
            # tmp_pose用于显示每一帧中的运动对象
            tmp_pose = np.zeros((h, w, 3), dtype=np.uint8)

            #print('rect:', (max(0, min_x), max(min_y, 0)), (min(max_x, w - 1), min(h - 1, max_y)))
            if max_x > 0 and max_y > 0 and min_y != max_y and min_x != max_x:
                pnt = getSkinBarycenterPos(frame[min_y:max_y, min_x:max_x])
                x, y = pnt
                #cv2.circle(pose, (x + min_x, y + min_y), 2, (255, 0, 255), 1)
                cv2.circle(frame, (x + min_x, y + min_y), 2, (0, 255, 255), 2)
                centers.append((x + min_x, y + min_y))
            cv2.imshow('tmp_pose', tmp_pose)
            cv2.imshow('frame', frame)
            cv2.waitKey(10)

        count += 1

    pose = np.zeros(size, dtype=np.uint8)
    centers = format_points(centers, old_size, size)

    linkPointsWithLine(centers, pose,method=method)
    pose = 255-pose
    return pose


def generate_onehandwrite(video, pose_size=(100,100), method="optskin"):

    if method == "optskin":
        pose = generate_onehandwrite_opt_skin(video, pose_size)
    elif method == "skin":
        pose = generate_onehandwrite_skin(video, pose_size)
    elif method == "optical":
        pose = generate_onehandwrite_optical(video, pose_size)

    else:
        return None
    return pose


def create_handwrite_dataset_optical(videos_path, save_dir, method, pose_size=(100,100)):
    start = time.time()
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)

    for video in videos_path:
        video_name = video.split('/')[-1].split('\\')[1].split('.')[0]
        if os.path.exists(os.path.join( save_dir, "{}.png".format(video_name) ) ):
            print("{}/{}.png 已经存在！".format(save_dir, video_name))
            continue
        pose = generate_onehandwrite(video, pose_size, method)
        pose = rover_img(pose, [x//2 for x in pose_size], -90)


        cv2.imwrite(os.path.join(save_dir, "{}.png".format(video_name)), pose)
        print("{} 转换成 {}/{}.png 成功！".format(video, save_dir, video_name))
    end = time.time()
    print("{} 转换共花费 {} 秒！".format(method, end-start) )
    pass


def increase_handwrite_dataset(save_dir="D:/Study/ML&CV/video_analysis/data_set/handwrite/increased_handwrite_optskin/"):
    """
    根据已有数据集扩充数据集，对原图进行左右旋转一定的角度作为新的数据加入到数据集中
    :param save_dir: 保存新增的数据的目录
    :return:
    """
    data_paths, label_names = get_handwrite_dataset()

    new_data = []
    new_label = []
    for f in data_paths:
        img = cv2.imread(f)

        r_1 = rotate_bound_white_bg(img,-17)
        r_2 = rotate_bound_white_bg(img, 16)
        label_name = f.split("/")[-1].split("_")[0]
        new_label.append(label_name)
        new_data.append( (r_1, os.path.join(save_dir,"{}_{}.png".format(label_name,
                                                label_names.count(label_name)+new_label.count(label_name) ) ) ) )
        new_label.append(label_name)
        new_data.append( (r_2, os.path.join(save_dir,"{}_{}.png".format(label_name,
                                                label_names.count(label_name)+new_label.count(label_name) ) ) ) )


    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    for i in new_data:
        if not os.path.exists(i[1]):
            cv2.imwrite(i[1], i[0])
        else:
            print("{} 已经存在".format(i[1]))

    pass


if __name__ == "__main__":
    pose = generate_onehandwrite_opt_skin(0)
    cv2.imshow("after transform", pose)
    cv2.waitKey(0)


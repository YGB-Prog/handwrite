from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from lib.config import config as cfg
from lib.utils.nms_wrapper import nms
from lib.utils.test import im_detect
from lib.nets.vgg16 import vgg16
from lib.utils.timer import Timer
from common.genhandwrite import mirroImage

CLASSES = ('__background__',
           'finger')
global count
count = 0


def vis_detections(im, class_name, dets, thresh=0.5):
    """
    用于显示图片中检测到的物体
    :param im: 被检测的图像
    :param class_name: 检测到的物体的类别
    :param dets: 含有多个检测到的框和分数，每一行代表检测到的一个种类，每一行的信息为[ x_min, y_min, x_max, y_max,类别概率]
    :param thresh: 概率的阈值，大于该值时才显示边界框
    :return:
    """
    print(dets)
    inds = np.where(dets[:, -1] >= thresh)[0]
    if len(inds) == 0:
        print("概率太低，当前帧未检测到手指")
        return None
    global count
    count += 1
    im = im[:, :, (2, 1, 0)]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(im, aspect='equal')
    bound = np.array([0, 0, 0, 0], dtype=np.float64)

    # 只画出概率最大的框
    bbox = dets[0, :4]
    bound = bbox
    score = dets[0, -1]

    ax.add_patch(
        plt.Rectangle((bbox[0], bbox[1]),
                      bbox[2] - bbox[0],
                      bbox[3] - bbox[1], fill=False,
                      edgecolor='red', linewidth=3.5)
    )
    ''''''
    ax.text(bbox[0], bbox[1] - 2,
            '{:s} '.format(class_name),
            bbox=dict(facecolor='blue', alpha=0.5),
            fontsize=14, color='white')

    # for i in inds:

    ax.set_title(('{} detections with '
                  'p({} | box) >= {:.3f}').format(class_name, class_name,
                                                  thresh),
                 fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.draw()
    plt.show()
    return bound


def demo(sess, net, img):
    """Detect object classes in an image using pre-computed object proposals."""

    im = img
    # Detect all object classes and regress object bounds
    timer = Timer()
    timer.tic()
    scores, boxes = im_detect(sess, net, im)
    timer.toc()
    print('Detection took {:.3f}s for {:d} object proposals\n'.format(timer.total_time, boxes.shape[0]))

    # Visualize detections for each class
    CONF_THRESH = 0.01
    NMS_THRESH = 0.1
    for cls_ind, cls in enumerate(CLASSES[1:]):
        cls_ind += 1  # because we skipped background
        cls_boxes = boxes[:, 4 * cls_ind:4 * (cls_ind + 1)]
        cls_scores = scores[:, cls_ind]
        dets = np.hstack((cls_boxes,
                          cls_scores[:, np.newaxis])).astype(np.float32)
        keep = nms(dets, NMS_THRESH)
        dets = dets[keep, :]
        dets = np.array(sorted(dets, key=lambda det: det[-1], reverse=True))
        inds = np.where(dets[:, -1] >= CONF_THRESH)[0]
        if len(inds) == 0:
            print("概率太低，当前帧未检测到手指")
            return None
        else:
            vis_detections(im, cls, dets, thresh=CONF_THRESH)
            return dets[0, :4]
        # 显示检测结果
        # bound = vis_detections(im, cls, dets, thresh=CONF_THRESH)


if __name__ == '__main__':
    """测试：从视频帧中检测手指"""
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    demonet = "vgg16"

    tfmodel = os.path.join('../resources', 'vgg16_faster_rcnn_iter_167.ckpt')
    print("tfmodel:", tfmodel)

    if not os.path.isfile(tfmodel + '.meta'):
        print(tfmodel)
        raise IOError(('{:s} not found.\nDid you download the proper networks from '
                       'our server and place them properly?').format(tfmodel + '.meta'))

    # set config
    tfconfig = tf.ConfigProto(allow_soft_placement=True)
    tfconfig.gpu_options.allow_growth = True

    # init session
    sess = tf.Session(config=tfconfig)
    # load network
    net = vgg16(batch_size=1)
    net.create_architecture(sess, "TEST", CLASSES.__len__(),
                            tag='default', anchor_scales=[8, 16, 32])
    saver = tf.train.Saver()
    saver.restore(sess, tfmodel)

    print('Loaded network {:s}'.format(tfmodel))

    video = "D:/Study/ML&CV/video_analysis/data_set/handwrite/videos/write_4/4_23.mp4"
    cam = cv2.VideoCapture(video)
    # 对原视频进行缩小，变为原来的0.6
    old_size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH) * 0.3),
                int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.3))

    imgs = []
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
        imgs.append(frame)
        # frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for idx, im_name in enumerate(imgs):
        print('~~~~~~~~~~~~No.{}/{}帧~~~~~~~~~~~~~~~~~~~~~~~'.format(idx, len(imgs)))
        demo(sess, net, im_name)

    print("在{} 帧中，共监测到 {} 帧中有手指！".format(len(imgs), count))
    # plt.show()

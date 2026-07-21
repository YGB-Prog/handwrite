import wx
import numpy as np
import cv2
import threading
import tensorflow as tf
from tensorflow.python.ops.signal.shape_ops import frame

tf.compat.v1.disable_eager_execution()  # 禁用即时执行
tf.compat.v1.placeholder = tf.compat.v1.placeholder  # 映射占位符接口

from common.genhandwrite import opticalFlowLines, format_points, linkPointsWithLine, restore_classfier, \
    LocalBinaryPattern, get_frames, getSkinBarycenterPos, mirroImage, minRectOfPoints, \
    getBraycenterOfContour, contourAreaBetween
import os
from common.dataset import CLASSES_NAMES


class MainWindow(wx.Frame):
    def __init__(self, title, size):
        wx.Frame.__init__(self, parent=None, title=title, size=size)
        icon = wx.Icon('./resources/learning.ico', wx.BITMAP_TYPE_ICO)
        self.SetIcon(icon)
        # 设置窗口的大小，并且大小不可变
        self.SetMaxSize(size)
        self.SetMinSize(size)
        self.size = size

        # self.right表示识别的结果是否正确，如果正确则输入文本框则不可以输入；在开始录像后也会使其值为False
        self.right = True
        # self.stopped表示录像是否结束，结束后其值为TRUE才能点击正确、错误按钮；否则不可点击
        self.stopped = True

        # 初始化摄像头
        self.initCamera()

        # 用于保存一次视频录制过程中获得帧，获得帧后并不立即显示，而是放在列表中，让处理帧的线程去处理
        self.allframes = []

        # 创建背景分割器
        # 基于高斯混合的背景分割器
        self.bs = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self.es = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        # 每次录完视频后形成的手写轨迹
        self.pose = None
        # 从视频帧中捕获的皮肤重心点
        self.braycenter_list = []

        # ui的主要字体
        self.font = wx.Font(11, wx.SCRIPT, wx.NORMAL, wx.BOLD, False)

        # 当程序不处于录像状态时，界面显示的位图
        img = cv2.imread('./resources/video.png')
        self.bitmap = self.getBitmapFromCVImage(img, self.frame_size)

        # 设置界面的透明性
        # self.SetTransparent(10)

        # 创建各个面板，ui分为三个面板，一个主面板，两个子面板，子面板分为左右子面板
        # 左面板用于显示录像和开始、暂停录像
        # 右面板用于显示识别的结果以及让用户决定识别是否正确，若错误则会显示文本框用于输入正确答案
        self.createPanels()

        # 对各个面板进行初始化
        self.initLefttPanel()
        self.initRightPanel()
        self.initMainPanel()

    def initCamera(self):
        # 录像的设备，需要获得录像设备的一些参数来对获得的帧进行修改
        self.camera = cv2.VideoCapture(0)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 400)
        self.frame_size = (
            int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def getBitmapFromCVImage(self, image, dsize):
        '''
        将cv2的图像文件转换为wxpython下的位图
        :param image: 通过cv2获得的图像，为numpy.ndarray类型
        :return: 若image不是None，则返回转换的位图；否则返回None
        '''

        if image is None:
            return None

        image = cv2.resize(image, dsize=dsize, interpolation=cv2.INTER_LANCZOS4)
        h, w = image.shape[0:2]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bitmap = wx.Bitmap.FromBuffer(w, h, image)
        return bitmap

    def createPanels(self):
        '''
        对象初始化时创建面板
        :return: 无
        '''
        self.main_panel = wx.Panel(self, wx.ID_ANY, self.size)
        self.left_subpanel = wx.Panel(self.main_panel, wx.ID_ANY,
                                      size=(int(self.size[0] * 0.68), int(self.size[1] * 0.9)))
        self.right_subpanel = wx.Panel(self.main_panel, wx.ID_ANY,
                                       size=(int(self.size[0] * 0.32), int(self.size[1] * 0.9)))

    def initMainPanel(self):
        '''
        初始化主面板，在主面板上设置布局，以及向布局中添加左右两个子面板
        :return: 无
        '''
        main_hbox = wx.BoxSizer(wx.HORIZONTAL)
        main_hbox.Add(self.left_subpanel)
        main_hbox.Add(self.right_subpanel)

        self.main_panel.SetSizer(main_hbox)

    def initLefttPanel(self):
        '''
        初始化左面板，并设置布局为垂直盒布局，并向卜布局中添加控件
        左面板中的控件有：
            static_bitmap：用于显示视频
            video_btn：初始化时为 'start'，点击后即开始录像，并且按钮名字变为'stop'，之后再点击就会停止录像

        :return: 无
        '''
        left_vbox = wx.BoxSizer(wx.VERTICAL)
        static_bitmap = wx.StaticBitmap(parent=self.left_subpanel, id=wx.ID_ANY, bitmap=self.bitmap,
                                        size=self.frame_size)

        video_btn = wx.Button(self.left_subpanel, id=wx.ID_ANY, label='开始')
        video_btn.Bind(wx.EVT_BUTTON, self.startVideo)

        import_btn = wx.Button(self.left_subpanel, id=wx.ID_ANY, label='导入视频')
        import_btn.Bind(wx.EVT_BUTTON, self.importVideo)

        left_vbox.Add(static_bitmap, flag=wx.CENTER)
        left_vbox.Add((-1, 6))
        left_vbox.Add(video_btn, flag=wx.CENTER)
        left_vbox.Add((-1, 8))
        left_vbox.Add(import_btn, flag=wx.CENTER)

        self.left_subpanel.SetOwnBackgroundColour('#666666')
        self.left_subpanel.SetSizer(left_vbox)

    def initRightPanel(self):
        '''
        初始化右面板，设置面板为垂直盒布局，并向布局中添加控件
        右面板中的控件有：
            static_bitmap：用于显示根据录像形成的运动轨迹图片
            predLabel：用于显示识别的结果
            right_btn：若识别结果正确，用户点击此按钮
            wrong_btn：若是别结果错误，用户点击此按钮
            right_vbox_hbox：用于放置right_btn 和 wrong_btn按钮的水平盒布局
            input：若识别结果错误则显示，用户输入正确的结果
        :return: 无
        '''
        right_vbox = wx.BoxSizer(wx.VERTICAL)
        # bitmap_width = self.right_subpanel.GetSize()[0] * 0.8
        bitmap_width = 256
        static_bitmap = wx.StaticBitmap(parent=self.right_subpanel, id=wx.ID_ANY, size=(bitmap_width, 220))
        static_bitmap.SetBackgroundColour('#000000')
        static_bitmap.SetMinSize((bitmap_width, 220))
        static_bitmap.SetMaxSize((bitmap_width, 220))

        predLabel = wx.StaticText(self.right_subpanel, wx.ID_ANY, '\n识别结果:',
                                  size=(self.right_subpanel.GetSize()[0] * 0.6, 35))
        predLabel.SetBackgroundColour('#000000')
        predLabel.SetForegroundColour('#ffffff')
        predLabel.SetOwnFont(self.font)

        right_vbox_hbox = wx.BoxSizer(wx.HORIZONTAL)

        right_vbox_hbox.Add((30, -1))

        right_vbox.Add(static_bitmap, flag=wx.CENTER | wx.TOP, border=10)
        right_vbox.Add((-1, 10))
        right_vbox.Add(predLabel, flag=wx.CENTER)

        self.right_subpanel.SetOwnBackgroundColour('#999999')

        self.right_subpanel.SetSizer(right_vbox)

    def predIsWrong(self, e):
        '''
        右面板中的wrong_btn的点击事件，用于处理识别错误的情况
        :param e: 点击事件
        :return: 无
        '''
        self.right = False
        print('prediction is wrong')
        self.right_subpanel.GetChildren()[4].SetBackgroundColour('#000000')
        self.right_subpanel.GetChildren()[4].SetForegroundColour('#ffffff')
        self.right_subpanel.GetChildren()[4].Enable()

    def startVideo(self, e):
        '''
        左面板中按钮的点击事件，当按钮label是start时，点击则开始录像；若label是stop，点击则停止录像
        :param e: 点击事件
        :return: 无
        '''
        if self.left_subpanel.GetChildren()[1].GetLabelText() == '开始':
            self.allframes.clear()
            self.braycenter_list.clear()
            # self.pose = np.zeros( (self.frame_size[1],self.frame_size[0],3), dtype=np.uint8)
            self.pose = np.zeros((200, 200, 3), dtype=np.uint8)
            self.right = True
            self.stopped = False
            self.right_subpanel.GetChildren()[0].ClearBackground()
            self.right_subpanel.GetChildren()[1].SetLabelText("\n识别结果:")

            self.left_subpanel.GetChildren()[1].SetLabelText('停止')
            getVideoThread = threading.Thread(target=self.getVideo)
            getVideoThread.setDaemon(True)
            getVideoThread.start()
        elif self.left_subpanel.GetChildren()[1].GetLabelText() == '停止':
            self.camera.release()
            self.left_subpanel.GetChildren()[1].SetLabelText('开始')
            self.stopped = True
            self.left_subpanel.GetChildren()[0].ClearBackground()
            self.left_subpanel.GetChildren()[0].SetBitmap(self.bitmap)
            cv2.imshow('frame:', frame[1])
            # for frame in self.allframes:
            #    cv2.imshow('frame:', frame)
            #    cv2.waitKey(0)

    def importVideo(self, e):

        dlg = wx.FileDialog(self, message=u"导入视频文件", defaultDir=os.getcwd(), defaultFile="")

        if dlg.ShowModal() == wx.ID_OK:
            paths = dlg.GetPaths()
            print(paths)
            for path in paths:
                if str(path).split("\\")[-1].split(".")[-1] in ("mp4",):
                    cam = cv2.VideoCapture(path)
                    if cam.get(3) > 640 or cam.get(4) >= 640:
                        fx = fy = min(640 / cam.get(3), 640 / cam.get(4))
                    else:
                        fx = fy = None
                    frames = get_frames(path, fx=fx, fy=fy)
                    # 修复手机竖屏视频被 OpenCV 当作横屏读取导致的画面旋转
                    # 若方向仍不对，可改为 ROTATE_90_COUNTERCLOCKWISE 或注释掉本行
                    frames = [cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE) for f in frames]
                    self.allframes = frames
                    self.pose = np.zeros((frames[0].shape[0], frames[0].shape[1], 3), dtype=np.uint8)
                    playVideoThread = threading.Thread(target=self.playVideo, args=(frames,))
                    playVideoThread.setDaemon(True)
                    playVideoThread.start()

                    processThread = threading.Thread(target=self.generateHandTraceMotionDetected)
                    processThread.setDaemon(True)
                    processThread.start()

        pass

    def playVideo(self, frames):
        fx = fy = min(self.frame_size[0] / frames[0].shape[0], self.frame_size[1] / frames[0].shape[1])

        for frame in frames:
            frame = cv2.resize(frame, (0, 0), fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
            bitmap = self.getBitmapFromCVImage(frame, self.frame_size)

            if bitmap == None:
                # self.left_subpanel.GetChildren()[0].ClearBackground()
                # self.camera.release()
                break
            self.left_subpanel.GetChildren()[0].SetBitmap(bitmap)
        pass

    def getVideo(self):
        '''
        开始摄像，将得到的帧显示在左面板上
        :return: 无
        '''
        self.initCamera()

        ''''''
        first = True
        while self.camera.isOpened():
            # print('is videoing')
            ret, frame = self.camera.read()
            if not ret:
                break
            frame = mirroImage(frame)
            frame = np.floor(np.power(frame / 255.0, 2.2) * 255)
            frame = frame.astype(np.uint8)
            self.allframes.append(frame)
            if first:
                self.pose = np.zeros((200, 200, 3), dtype=np.uint8)
                first = False

            bitmap = self.getBitmapFromCVImage(frame, self.frame_size)

            if bitmap == None:
                # self.left_subpanel.GetChildren()[0].ClearBackground()
                # self.camera.release()

                break
            self.left_subpanel.GetChildren()[0].SetBitmap(bitmap)
        self.camera.release()
        # 启动处理帧的线程
        # 不进行运动区域检测
        # processFrameThread = threading.Thread(target=self.generateHandTrace)
        # 进行运动区域检测后在检测肤色区域
        processFrameThread = threading.Thread(target=self.generateHandTraceMotionDetected)
        processFrameThread.setDaemon(True)
        processFrameThread.start()

    def generateHandTraceMotionDetected(self):
        '''
        在检测肤色的中心点之前先检测运动区域
        :return:
        '''

        # 对原视频进行缩小，变为原来的0.6
        h, w = self.allframes[0].shape[0:2]
        print("frame,shape:{}".format(self.allframes[0].shape))
        old_size = (int(w * 1), int(h * 1))
        prevgray = None
        count = 1

        self.braycenter_list = []
        while count < self.allframes.__len__():
            frame = self.allframes[count]
            frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prevgray is None:
                prevgray = frame_gray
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
                    cv2.circle(frame, (x + min_x, y + min_y), 2, (0, 255, 255), 12)
                    self.braycenter_list.append((int((x // 2 + min_x)), int((y // 2 + min_y))))

                # 在视频帧中标记处运动框
                cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (255, 255, 0))
                frame = cv2.resize(frame, old_size, interpolation=cv2.INTER_AREA)
                cv2.imshow('frame', frame)
                cv2.waitKey(10)

            count += 1

        # 注意在转换尺寸时图片的长宽顺序与控件的长宽顺序相反
        static_bitmap_size = (tuple(self.right_subpanel.GetChildren()[0].GetSize())[1],
                              tuple(self.right_subpanel.GetChildren()[0].GetSize())[0])

        centers = format_points(self.braycenter_list, (frame.shape[0] // 2, frame.shape[1] // 2), (200, 200))
        linkPointsWithLine(centers, self.pose, method="besizer")
        self.pose = 255 - self.pose

        (x_min, y_min), (x_max, y_max) = minRectOfPoints(centers)
        pose_center = ((x_min + x_max) // 2, (y_min + y_max) // 2)

        h, w = self.pose.shape[0:2]
        # 将轨迹平移到图片中央
        M = np.float32([[1, 0, w // 2 - pose_center[0]], [0, 1, h // 2 - pose_center[1]]])
        self.pose = cv2.warpAffine(self.pose, M, (w, h), self.pose, borderValue=(255, 255, 255))

        cv2.imshow("pose", self.pose)
        cv2.waitKey(100)
        self.recognize_cnn(self.pose)
        w, h = static_bitmap_size
        pose_bitmap = self.getBitmapFromCVImage(self.pose, dsize=(h, w))
        self.right_subpanel.GetChildren()[0].SetBitmap(pose_bitmap)
        for pnt in self.braycenter_list:
            cv2.circle(self.allframes[0], pnt, 3, (1, 0, 0), 4)
        cv2.destroyAllWindows()

    def load_model(self, model_path):
        num_classes = len(CLASSES_NAMES)
        # 定义Placeholder，存放输入和标签
        # 修改代码，适应版本
        datas_placeholder = tf.compat.v1.placeholder(tf.float32, [None, 28, 28, 3])
        labels_placeholder = tf.compat.v1.placeholder(tf.int32, [None])
        # datas_placeholder = tf.placeholder(tf.float32, [None, 28, 28, 3])
        # labels_placeholder = tf.placeholder(tf.int32, [None])

        # 存放DropOut参数的容器，训练时为0.25，测试时为0
        dropout_placeholdr = tf.compat.v1.placeholder(tf.float32)
        # dropout_placeholdr = tf.placeholder(tf.float32)

        # 定义卷积层, 20个卷积核, 卷积核大小为5，用Relu激活
        conv0 = tf.compat.v1.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
        # conv0 = tf.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
        # 定义max-pooling层，pooling窗口为2x2，步长为2x2
        pool0 = tf.compat.v1.layers.max_pooling2d(conv0, [2, 2], [2, 2])
        # pool0 = tf.layers.max_pooling2d(conv0, [2, 2], [2, 2])

        # 定义卷积层, 40个卷积核, 卷积核大小为4，用Relu激活
        conv1 = tf.compat.v1.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
        # conv1 = tf.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
        # 定义max-pooling层，pooling窗口为2x2，步长为2x2
        pool1 = tf.compat.v1.layers.max_pooling2d(conv1, [2, 2], [2, 2])
        # pool1 = tf.layers.max_pooling2d(conv1, [2, 2], [2, 2])

        # 将3维特征转换为1维向量
        flatten = tf.compat.v1.layers.flatten(pool1)
        # flatten = tf.layers.flatten(pool1)
        # 全连接层，转换为长度为100的特征向量
        fc = tf.compat.v1.layers.dense(flatten, 400, activation=tf.nn.relu)
        # fc = tf.layers.dense(flatten, 400, activation=tf.nn.relu)

        # 加上DropOut，防止过拟合
        dropout_fc = tf.compat.v1.layers.dropout(fc, dropout_placeholdr)
        # dropout_fc = tf.layers.dropout(fc, dropout_placeholdr)

        # 未激活的输出层
        logits = tf.compat.v1.layers.dense(dropout_fc, num_classes)
        # logits = tf.layers.dense(dropout_fc, num_classes)

        predicted_labels = tf.arg_max(logits, 1)

        # 利用交叉熵定义损失
        losses = tf.nn.softmax_cross_entropy_with_logits(
            labels=tf.one_hot(labels_placeholder, num_classes),
            logits=logits
        )
        # 平均损失
        mean_loss = tf.reduce_mean(losses)

        # 定义优化器，指定要优化的损失函数
        optimizer = tf.train.AdamOptimizer(learning_rate=1e-2).minimize(losses)

        with tf.Session().as_default() as self.sess:
            # 用于保存和载入模型
            saver = tf.train.Saver()
            # 如果是测试，载入参数
            saver.restore(self.sess, model_path)

        return self.sess, datas_placeholder, labels_placeholder, dropout_placeholdr, predicted_labels

    def recognize_cnn(self, pose):
        num_classes = len(CLASSES_NAMES)
        # 定义Placeholder，存放输入和标签
        # 修改代码，适应版本
        datas_placeholder = tf.compat.v1.placeholder(tf.float32, [None, 28, 28, 3])
        labels_placeholder = tf.compat.v1.placeholder(tf.int32, [None])
        # datas_placeholder = tf.placeholder(tf.float32, [None, 28, 28, 3])
        # labels_placeholder = tf.placeholder(tf.int32, [None])

        # 存放DropOut参数的容器，训练时为0.25，测试时为0
        # 修改代码，适应版本
        dropout_placeholdr = tf.compat.v1.placeholder(tf.float32)
        # dropout_placeholdr = tf.placeholder(tf.float32)

        # 定义卷积层, 20个卷积核, 卷积核大小为5，用Relu激活
        conv0 = tf.compat.v1.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
        # conv0 = tf.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
        # 定义max-pooling层，pooling窗口为2x2，步长为2x2
        pool0 = tf.compat.v1.layers.max_pooling2d(conv0, [2, 2], [2, 2])
        # pool0 = tf.layers.max_pooling2d(conv0, [2, 2], [2, 2])

        # 定义卷积层, 40个卷积核, 卷积核大小为4，用Relu激活
        conv1 = tf.compat.v1.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
        # conv1 = tf.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
        # 定义max-pooling层，pooling窗口为2x2，步长为2x2
        pool1 = tf.compat.v1.layers.max_pooling2d(conv1, [2, 2], [2, 2])
        # pool1 = tf.layers.max_pooling2d(conv1, [2, 2], [2, 2])

        # 将3维特征转换为1维向量
        flatten = tf.compat.v1.layers.flatten(pool1)
        # flatten = tf.layers.flatten(pool1)

        # 全连接层，转换为长度为100的特征向量
        fc = tf.compat.v1.layers.dense(flatten, 400, activation=tf.nn.relu)
        # fc = tf.layers.dense(flatten, 400, activation=tf.nn.relu)

        # 加上DropOut，防止过拟合
        dropout_fc = tf.compat.v1.layers.dropout(fc, dropout_placeholdr)
        # dropout_fc = tf.layers.dropout(fc, dropout_placeholdr)

        # 未激活的输出层
        logits = tf.compat.v1.layers.dense(dropout_fc, num_classes)
        # logits = tf.layers.dense(dropout_fc, num_classes)

        predicted_labels = tf.argmax(logits, 1)
        # predicted_labels = tf.arg_max(logits, 1)

        # 利用交叉熵定义损失
        losses = tf.nn.softmax_cross_entropy_with_logits(
            labels=tf.one_hot(labels_placeholder, num_classes),
            logits=logits
        )

        # 用于保存和载入模型
        saver = tf.compat.v1.train.Saver()

        with tf.compat.v1.Session().as_default() as sess:
            print("测试模式")
            # 如果是测试，载入参数
            saver.restore(sess, "./model/image_model")
            # sess, datas_placeholder, labels_placeholder, dropout_placeholdr, predicted_labels = load_model(model_path)
            print("从{}载入模型".format("model/image_model"))
            # label和名称的对照关系
            label_name_dict = dict(zip([range(CLASSES_NAMES.__len__())], CLASSES_NAMES))

            # pose = cv2.cvtColor(pose, cv2.COLOR_GRAY2BGR, pose)
            image = cv2.resize(pose, (28, 28), pose, interpolation=cv2.INTER_AREA)
            cv2.imwrite("test.png", image)
            # print("test:", image)
            datas = np.array(image) / 255.0
            datas = np.array([datas])
            labels = np.array([])
            print("shape of datas: {}\tshape of labels: {}".format(datas.shape, labels.shape))
            # 定义输入和Label以填充容器，测试时dropout为0
            test_feed_dict = {
                datas_placeholder: datas,
                labels_placeholder: labels,
                dropout_placeholdr: 0
            }
            predicted_labels_val = sess.run(predicted_labels, feed_dict=test_feed_dict)
            # 真实label与模型预测label
            print(predicted_labels_val)
            for idx, predicted_label in enumerate(predicted_labels_val):
                # 将label id转换为label名
                # real_label_name = CLASSES_NAMES[labels[idx]]
                predicted_label_name = CLASSES_NAMES[predicted_label]
                print(" => {}".format(predicted_label_name))
                self.right_subpanel.GetChildren()[1].SetLabelText("{}: {}".format("识别结果",
                                                                                  predicted_label_name))

    def recognize(self, pose):
        try:
            self.__getattribute__("model")
        except AttributeError as e:
            self.lbp_lbexactor = LocalBinaryPattern(9, 3)
            self.model = restore_classfier("./model/model_optskin.pickle")
            print("加载 {} 模型成功".format("./model/model_optskin.pickle"))

        img = cv2.cvtColor(pose, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (100, 100), img, interpolation=cv2.INTER_AREA)
        h, w = img.shape[0:2]
        img = mirroImage(img)
        img = mirroImage(img)

        # 特征提取的方法
        hist = self.lbp_lbexactor.describe(image=img)
        result = self.model.predict(np.reshape(hist, (1, -1)))
        self.right_subpanel.GetChildren()[1].SetLabelText("{}: {}".format("识别结果",
                                                                          CLASSES_NAMES[result[0]]))

    def generateHandTrace(self):
        '''
        直接在完整的视频帧中检测肤色的重心点
        :return:
        '''
        count = 0
        t = cv2.getTickCount()
        print("frame_size:", self.allframes[0].shape)
        while count < self.allframes.__len__():
            self.processFrame(self.allframes[count])
            print('process frame ', count, 'successfully ...')
            count += 1

        print('frames have been processed  successfully !')
        print('total cost ', (cv2.getTickCount() - t) / (cv2.getTickFrequency()), ' seconds for ', count, ' frames!')
        for pnt in self.braycenter_list:
            cv2.circle(self.allframes[0], pnt, 3, (1, 0, 0), 4)
        cv2.imshow("所有点的位置", self.allframes[0])
        cv2.waitKey(0)
        linkPointsWithLine(self.braycenter_list, self.pose)
        # 注意在转换尺寸时图片的长宽顺序与控件的长宽顺序相反
        static_bitmap_size = (tuple(self.right_subpanel.GetChildren()[0].GetSize())[1],
                              tuple(self.right_subpanel.GetChildren()[0].GetSize())[0])
        self.pose = cv2.resize(self.pose, static_bitmap_size, interpolation=cv2.INTER_AREA)
        self.pose = 255 - self.pose
        pose_bitmap = self.getBitmapFromCVImage(self.pose, dsize=self.pose.shape[0:2])
        self.right_subpanel.GetChildren()[0].SetBitmap(pose_bitmap)

    def processFrame(self, frame, offset=(0, 0)):
        '''
        传入图片，找出图片中肤色区域的重心，若存在多个独立的肤色区域，则每个独立的肤色区域会有一个重心
        :param frame: 输入的图片
        :param offset: 输入的图片的左上角坐标的位移
        :return:
        '''
        # 去除背景
        masked_frame = self.bs.apply(frame)
        # 二值化阈值处理
        thres = cv2.threshold(masked_frame.copy(), 244, 255, cv2.THRESH_BINARY)[1]
        dilated = cv2.dilate(thres, self.es, iterations=2)
        erode = cv2.erode(dilated, self.es)
        # 获得经过背景分割后的图片的轮廓，在轮廓中找到轮廓大于一定值的轮廓
        # 认为这个轮廓包含运动目标，以这个轮廓画一个矩形所得到的图片称为疑似目标区域
        # 将疑似目标区域送入皮肤检测函数中，检测出区域中皮肤轮廓的重心，以此作为运动的重心
        image, contours, hierarchy = cv2.findContours(erode, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 在所有的轮廓中找到可能是运动目标的轮廓
        possible_contours = contourAreaBetween(contours, min=4000, max=120000)
        # 在这些疑似目标区域中检测皮肤区域重心，如果存在皮肤区域，则将重心标出
        braycenters = getBraycenterOfContour(frame=frame, contours=possible_contours, offset=offset)
        # braycenters = [()]
        self.braycenter_list.extend(braycenters)


def testUI(title, size):
    app = wx.App()
    win = MainWindow(title=title, size=size)
    win.Show()
    app.MainLoop()


def main():
    testUI('手写行为识别', (1000, 620))


if __name__ == '__main__':
    main()

#coding=utf-8

import os
import numpy as np
import tensorflow as tf
import cv2

from common.dataset import CLASSES_NAMES

# 数据文件夹
data_dir = "D:/Study/ML&CV/video_analysis/data_set/handwrite/handwrite_optskin/"
# 训练还是测试
train = False
# 模型文件路径
model_path = "../model/image_model"

is_one_hot = False

def spilt_data(all_data, all_label, test_rate=0.15):
    """
    将数据集分割成训练集和测试集
    :param all_data: 传入的数据
    :param all_label: 传入的数据对应的标签
    :param test_rate: 测试集占的比例
    :return: 返回训练集的数据，训练集数据的标签，测试集的数据，测试集数据的标签
    """

    # 分层抽样
    label_kinds = np.unique(all_label)
    cls_data_label = {}
    for label in label_kinds:
        cls_data_label[label] = []

    for idx, label in enumerate(all_label):
        cls_data_label[label].append((all_data[idx]))

    test_label = []
    test_data = []
    train_label = []
    train_data = []
    for label in label_kinds:
        cls_num = len(cls_data_label[label])
        test_num = int(cls_num * test_rate)
        print("{} 总数为 {}, 测试数量:{}, 训练数量:{}".format(label, cls_num, test_num, cls_num - test_num))
        np.random.shuffle(cls_data_label[label])
        test_label.extend([label for i in range(test_num)])
        test_data.extend(cls_data_label[label][0:test_num])
        train_label.extend([label for i in range(cls_num - test_num)])
        train_data.extend(cls_data_label[label][test_num:])

    return train_data, train_label, test_data, test_label

    pass


# 从文件夹读取图片和标签到numpy数组中
# 标签信息在文件名中，例如1_40.jpg表示该图片的标签为1
def read_data(data_dir, one_hot=False):
    datas = []
    labels = []
    fpaths = []
    for fname in os.listdir(data_dir):
        if fname.split("_")[0] not in CLASSES_NAMES:
            continue
        fpath = os.path.join(data_dir, fname)
        fpaths.append(fpath)
        image = cv2.imread(fpath)
        image = cv2.resize(image,(28,28), image, interpolation=cv2.INTER_AREA)
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY, image)
        data = np.array(image) / 255.0
        #data = np.reshape(data,(28,28,1))
        print("{} data.shape:{}".format(fname, data.shape))
        if not one_hot:
            label = CLASSES_NAMES.index(fname.split("_")[0])
        else:
            label = [ 0.0 for x in range(len(CLASSES_NAMES) ) ]
            label[CLASSES_NAMES.index(fname.split("_")[0])] = 1.0
        datas.append(data)
        labels.append(label)

    datas = np.array(datas)
    labels = np.array(labels)

    print("shape of datas: {}\tshape of labels: {}".format(datas.shape, labels.shape))
    return fpaths, datas, labels


def train(datas, labels):
    num_classes = len(CLASSES_NAMES)
    # 定义Placeholder，存放输入和标签
    datas_placeholder = tf.placeholder(tf.float32, [None, 28, 28, 3])
    if is_one_hot:
        labels_placeholder = tf.placeholder(tf.float32, [None, len(CLASSES_NAMES) ] )
    else:
        labels_placeholder = tf.placeholder(tf.int32, [None])

    # 存放DropOut参数的容器，训练时为0.25，测试时为0
    dropout_placeholdr = tf.placeholder(tf.float32)

    # 定义卷积层, 20个卷积核, 卷积核大小为5，用Relu激活
    conv0 = tf.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
    # 定义max-pooling层，pooling窗口为2x2，步长为2x2
    pool0 = tf.layers.max_pooling2d(conv0, [2, 2], [2, 2])

    # 定义卷积层, 40个卷积核, 卷积核大小为4，用Relu激活
    conv1 = tf.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
    # 定义max-pooling层，pooling窗口为2x2，步长为2x2
    pool1 = tf.layers.max_pooling2d(conv1, [2, 2], [2, 2])

    # 将3维特征转换为1维向量
    flatten = tf.layers.flatten(pool1)

    # 全连接层，转换为长度为100的特征向量
    fc = tf.layers.dense(flatten, 400, activation=tf.nn.relu)

    # 加上DropOut，防止过拟合
    dropout_fc = tf.layers.dropout(fc, dropout_placeholdr)

    # 未激活的输出层
    logits = tf.layers.dense(dropout_fc, num_classes)

    # 利用交叉熵定义损失
    losses = tf.nn.softmax_cross_entropy_with_logits(
        labels=tf.one_hot(labels_placeholder, num_classes),
        logits=logits
    )
    # 平均损失
    mean_loss = tf.reduce_mean(losses)

    # 定义优化器，指定要优化的损失函数
    optimizer = tf.train.AdamOptimizer(learning_rate=1e-2).minimize(losses)

    # 用于保存和载入模型
    saver = tf.train.Saver()

    with tf.Session() as sess:
        print("训练模式")
        # 如果是训练，初始化参数
        sess.run(tf.global_variables_initializer())
        # 定义输入和Label以填充容器，训练时dropout为0.25
        train_feed_dict = {
            datas_placeholder: datas,
            labels_placeholder: labels,
            dropout_placeholdr: 0.25
        }
        for step in range(500):
            _, mean_loss_val = sess.run([optimizer, mean_loss], feed_dict=train_feed_dict)

            if step % 1 == 0:
                print("step = {}\tmean loss = {}".format(step, mean_loss_val))

        saver.save(sess, model_path)
        print("训练结束，保存模型到{}".format(model_path))
    pass


def load_model(model_path):
    num_classes = len(CLASSES_NAMES)
    # 定义Placeholder，存放输入和标签
    datas_placeholder = tf.placeholder(tf.float32, [None, 28, 28, 3])
    if is_one_hot:
        labels_placeholder = tf.placeholder(tf.float32, [None, len(CLASSES_NAMES)])
    else:
        labels_placeholder = tf.placeholder(tf.int32, [None])

    # 存放DropOut参数的容器，训练时为0.25，测试时为0
    dropout_placeholdr = tf.placeholder(tf.float32)

    # 定义卷积层, 20个卷积核, 卷积核大小为5，用Relu激活
    conv0 = tf.layers.conv2d(datas_placeholder, 20, 5, activation=tf.nn.relu)
    # 定义max-pooling层，pooling窗口为2x2，步长为2x2
    pool0 = tf.layers.max_pooling2d(conv0, [2, 2], [2, 2])

    # 定义卷积层, 40个卷积核, 卷积核大小为4，用Relu激活
    conv1 = tf.layers.conv2d(pool0, 40, 4, activation=tf.nn.relu)
    # 定义max-pooling层，pooling窗口为2x2，步长为2x2
    pool1 = tf.layers.max_pooling2d(conv1, [2, 2], [2, 2])

    # 将3维特征转换为1维向量
    flatten = tf.layers.flatten(pool1)

    # 全连接层，转换为长度为100的特征向量
    fc = tf.layers.dense(flatten, 400, activation=tf.nn.relu)

    # 加上DropOut，防止过拟合
    dropout_fc = tf.layers.dropout(fc, dropout_placeholdr)

    # 未激活的输出层
    logits = tf.layers.dense(dropout_fc, num_classes)

    predicted_labels = tf.arg_max(logits, 1)

    # 利用交叉熵定义损失
    losses = tf.nn.softmax_cross_entropy_with_logits(
        labels=tf.one_hot(labels_placeholder, num_classes),
        logits=logits
    )

    # 用于保存和载入模型
    saver = tf.train.Saver()
    with tf.Session().as_default() as sess:
        # 如果是测试，载入参数
        saver.restore(sess, model_path)

    return sess,datas_placeholder, labels_placeholder, dropout_placeholdr, predicted_labels

def test(datas, labels):
    print("测试模式")
    # 如果是测试，载入参数
    sess, datas_placeholder, labels_placeholder, dropout_placeholdr, predicted_labels = load_model(model_path)
    print("从{}载入模型".format(model_path))

    # 定义输入和Label以填充容器，测试时dropout为0
    test_feed_dict = {
        datas_placeholder: datas,
        labels_placeholder: labels,
        dropout_placeholdr: 0
    }
    predicted_labels_val = sess.run(predicted_labels, feed_dict=test_feed_dict)
    # 真实label与模型预测label

    print(predicted_labels_val)

    allErrCount = 0
    errCount = {}
    for i in range(len(CLASSES_NAMES)):
        errCount[i] = 0
    for idx, r in enumerate(predicted_labels_val):
        if labels[idx] != r:
            errCount[labels[idx]] += 1

    for k in errCount:
        allErrCount += errCount.get(k, 0)

    for idx, cls in enumerate(CLASSES_NAMES):
        if test_label.count(idx) == 0:
            print("{} 测试数量为0！".format(cls))
            continue
        print("{} 测试数量:{}, 预测错误的数量:{}, 错误率:{:.6f} ".format(cls, test_label.count(idx),
                                                           errCount.get(idx, 0),
                                                           errCount.get(idx, 0) / test_label.count(idx)))

    print("总的测试数量:{} 总的错误数量: {}.".format(len(test_data), allErrCount))
    print("平均错误率是:{:.6f}".format(allErrCount / len(test_label)))

    for idx, predicted_label in enumerate(predicted_labels_val):
        # 将label id转换为label名
        real_label_name = CLASSES_NAMES[labels[idx]]
        predicted_label_name = CLASSES_NAMES[predicted_label]
        print("{} => {}".format(real_label_name, predicted_label_name))

pass

if __name__ == "__main__":
    fpaths, datas, labels = read_data(data_dir, one_hot=False)
    train_data, train_label, test_data, test_label = spilt_data(datas, labels)
    #train(datas, labels)
    test(test_data, test_label)
    pass
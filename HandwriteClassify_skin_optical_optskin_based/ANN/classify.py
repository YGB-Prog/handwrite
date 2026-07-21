import numpy as np
import scipy.special
import cv2
from common.dataset import get_handwrite_dataset,CLASSES_NAMES,spilt_data,load_data

"""
ANN分类器
"""


class NeuralNetwork:
    """
    人工神经网络类，用于训练数据和预测类别
    """

    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        """

        :param inputnodes: 输入层的结点数，即一幅图像的像素数
        :param hiddennodes: 隐层的节点数
        :param outputnodes: 输出的结点数，即类别数
        :param learningrate: 学习率
        """

        self.inodes = inputnodes
        self.onodes = outputnodes
        self.hnodes = hiddennodes

        #使用正态分布采样权重，均值为0.0，表准方差为传入链接数目的开方
        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5), (self.hnodes, self.inodes) )
        self.who = np.random.normal(0.0, pow(self.onodes, -0.5), (self.onodes, self.hnodes) )

        self.lr = learningrate

        self.activation_func = lambda x:scipy.special.expit(x)
        pass

    def train(self, input_list, targets_list):
        #将一维的输入向量转化为二维数组
        inputs = np.array(input_list, ndmin=2).T
        targets = np.array(targets_list, ndmin=2).T

        #计算隐藏层的组合输入
        hidden_inputs = np.dot(self.wih, inputs)
        #计算隐藏层的输出
        hidden_outputs = self.activation_func(hidden_inputs)
        #计算输出层的组合输入
        final_inputs = np.dot(self.who, hidden_outputs)
        #计算输出层的最终输出
        final_outputs = self.activation_func(final_inputs)

        #计算输出层的误差
        output_errors = targets - final_outputs
        #计算隐藏层的误差
        hidden_errors = np.dot(self.who.T, output_errors)

        #更新隐藏层到输出层间的权重
        self.who += self.lr * np.dot((output_errors * final_outputs * (1 - final_outputs )),
                                     np.transpose(hidden_outputs) )
        #更新输入层到隐藏层的权重
        self.wih += self.lr * np.dot( (hidden_errors * hidden_outputs * (1 - hidden_outputs )),
                                    np.transpose(inputs) )



    def query(self, inputs_list):
        inputs = np.array(inputs_list, ndmin=2).T

        hidden_inputs = np.dot(self.wih, inputs)
        hidden_outputs = self.activation_func(hidden_inputs)

        final_inputs = np.dot(self.who, hidden_outputs)
        final_outputs = self.activation_func(final_inputs)

        return final_outputs


def train_ann(nn, train_data, train_label):
    """用于训练ANN分类模型"""
    for idx, recoder in enumerate(train_data):
        inputs = (np.asfarray(recoder) / 255.0 * 0.99) + 0.01
        targets = np.zeros(output_nodes) + 0.01
        targets[train_label[idx]] = 0.99
        # print("label:{}  targets:{}  inputs.len:{}".format(train_label[idx], targets, len(inputs)))
        nn.train(inputs, targets)
        pass

def test_ann(nn, test_data, test_label):
    """用于测试分类模型"""
    scorecard = []

    for idx, recoder in enumerate(test_data):
        correct_label = test_label[idx]
        inputs = (np.asfarray(recoder) / 255.0 * 0.99) + 0.01
        outputs = nn.query(inputs)
        label = np.argmax(outputs)
        if (label == correct_label):
            scorecard.append(1)
        else:
            scorecard.append(0)
            cv2.imshow("{}=>{}".format(CLASSES_NAMES[correct_label], CLASSES_NAMES[label]),
                       cv2.resize(np.reshape(recoder, (28, 28)), (100, 100)))
            print("{} 错误识别成 {}".format(CLASSES_NAMES[correct_label], CLASSES_NAMES[label]))
            print("{}".format(outputs))
            cv2.waitKey(10)
            cv2.destroyAllWindows()
            pass
        pass

    scorecard_array = np.asarray(scorecard)
    print("performance = ", scorecard_array.sum() / scorecard_array.size)

if __name__ == "__main__":
    epochs = 200
    input_nodes = 784
    hidden_nodes = 150
    output_nodes = CLASSES_NAMES.__len__()

    learning_rate = 0.008

    nn = NeuralNetwork(input_nodes, hidden_nodes, output_nodes, learning_rate)

    data, label = get_handwrite_dataset(kinds=CLASSES_NAMES)
    train_data_file, train_label_names, test_data_file, test_label_names = spilt_data(data, label)
    train_data, train_label = load_data(train_data_file, train_label_names, size=(28, 28), fet_method="")
    test_data, test_label = load_data(test_data_file, test_label_names, size=(28, 28), fet_method="")

    for e in range(epochs):
        train_ann(nn, train_data, train_label)


    test_ann(nn, test_data, test_label)

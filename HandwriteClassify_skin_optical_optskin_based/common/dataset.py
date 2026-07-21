"""
导入数据集：
导入手写视频数据集、手写轨迹数据集

手写视频数据集的规格：
    每个手写视频的格式为write_字符.mp4；

手写轨迹数据集的规格：
    每个手写轨迹为一张图片，图片大小为 50*50，为灰度图像，数据类型为uint8

"""
import numpy as np
import os
import cv2
from skimage import feature
from sklearn.decomposition import PCA,SparsePCA

#手写视频所在的目录
VIDEO_BASE_DIR = "D:/Study/ML&CV/video_analysis/data_set/handwrite/videos/"
#手写轨迹图片数据集所在的目录
HANDWRITE_BASE_DIR = "D:/Study/ML&CV/video_analysis/data_set/handwrite/handwrite_optskin/"
#参加训练的数据的类别
CLASSES_NAMES = ["0", "1","2","3","4", "5", "6", "7", "8", "9", "A","B","C","D", "E", "F", "G", "H"]
#PCA特征提取器，在调用pca()方法后会被赋予有效值
MYPCA = None

class LocalBinaryPattern:
    """
    lbp特征提取器
    """

    def __init__(self,numpoints,radius):
        self.numpoints = numpoints
        self.radius = radius

    def describe(self,image,eps=1e-7):
        #采用整体的lbp
        lbp = feature.local_binary_pattern(image=image,P=self.numpoints,
                                           R=self.radius,method='uniform')
        hist, _ = np.histogram(lbp.ravel(),
                               bins=np.arange(0, self.numpoints + 3),
                               range=(0, self.numpoints + 2))

        hist = hist.astype('float')
        hist /= (hist.sum()+eps)

        '''
        #进行分割的lbp
        hist = np.ndarray((416,), dtype='float64')
        cells = self.get_cell(image=image, row=4, col=4)

        for i in range(16):
            lbp = feature.local_binary_pattern(image=cells[1],P=self.numpoints,
                                           R=self.radius,method='uniform')
            cellhist,_=np.histogram(lbp.ravel(),bins=np.arange(0,self.numpoints+3),
                                range=(0,self.numpoints+2))
            cellhist = cellhist.astype('float')
            cellhist /= (cellhist.sum()+eps)
            hist[i*26:(i+1)*26] = cellhist'''

        return hist

    #对图像进行分割
    def get_cell(self,image,row=4,col=4):
        h,w = image.shape[0],image.shape[1]
        hcell = int(h/row)       #每一个cell的高度
        wcell = int(w/col)       #每一个cell的宽度
        cells = np.zeros((row * col,hcell,wcell))
        index = 0
        for i in range(row):
            for j in range(col):
                cells[index,:,:] = image[i*hcell:(i+1)*hcell,j*wcell:(j+1)*wcell]
                index += 1
        return cells


def get_video_dataset(video_base_dir=None,kinds=[]):
    """
    读取系统中的手写视频文件的路径
    :param video_base_dir: 手写视频数据集的文件夹
    :param kinds: 需要读取的手写视频的种类
    :return: 返回手写视频文件的路径的列表，手写视频文件的种类
    """
    if video_base_dir is None:
        video_base_dir = VIDEO_BASE_DIR
    if kinds != []:
        kinds = kinds

    videos_data = []
    videos_label = []

    for folder in os.listdir(video_base_dir):
        label = folder[-1]
        if kinds != [] and label not in kinds:
            continue
        for file in os.listdir(os.path.join(video_base_dir,folder)):
            videos_data.append(os.path.join(video_base_dir, folder, file) )
            videos_label.append(label)

    return videos_data, videos_label

def get_handwrite_dataset(handwrite_base_dir=None,kinds=None):
    """
    读取系统中的手写轨迹文件的路径
    :param handwrite_base_dir: 手写轨迹数据集的文件夹
    :param kinds: 需要读取的手写轨迹的种类
    :return: 返回手写轨迹文件的路径的列表，手写轨迹文件的种类
    """
    if handwrite_base_dir is None:
        handwrite_base_dir = HANDWRITE_BASE_DIR
    if kinds != []:
        kinds = kinds

    handwrite_data = []
    handwrite_label = []

    for file in os.listdir(handwrite_base_dir):
        label = file.split("_")[0]
        if kinds!=None and label not in kinds:
            continue
        handwrite_data.append(os.path.join(handwrite_base_dir, file) )
        handwrite_label.append(label)

    return handwrite_data, handwrite_label

def spilt_data(all_data, all_label,test_rate=0.2):
    """
    将数据集分割成训练集和测试集
    :param all_data: 传入的数据
    :param all_label: 传入的数据对应的标签
    :param test_rate: 测试集占的比例
    :return: 返回训练集的数据，训练集数据的标签，测试集的数据，测试集数据的标签
    """


    #分层抽样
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

        cls_num = len( cls_data_label[label ])
        test_num = int(cls_num*test_rate)
        print("{} 总数为 {}, 测试数量:{}, 训练数量:{}".format(label, cls_num, test_num, cls_num-test_num))
        np.random.shuffle(cls_data_label[label] )
        test_label.extend([ label for i in range( test_num)])
        test_data.extend( cls_data_label[label][0:test_num])
        train_label.extend([ label for i in range( cls_num-test_num)])
        train_data.extend( cls_data_label[label][test_num:])


    return train_data,train_label,test_data,test_label

    pass


def load_data(data_file_path, label_names, size=(50,50), fet_method="lbp",n=3):
    """
    传入手写轨迹图片的路径列表和标签名字列表，以及期望的进行训练的手写轨迹图片的大小，加载数据并返回数据和标签
    :param data_file_path: 手写轨迹图片数据集中每个图片的路径
    :param label_names: 手写轨迹图片的每个图片对应的字符
    :param size: 期望参加训练的数据的大小
    :param fet_method: 特征提取的方法，支持lbp和pca或者直接将原始数据作为训练（测试）数据
    :param n: r如果使用pca，n为期望提取的特征数
    :return: 数据的列表，和经过映射后的标签列表
    """
    lbp_lbexactor = LocalBinaryPattern(9,3)
    data = []
    label = []
    #print(train_label_names)
    for idx, file in enumerate(data_file_path):
        #print(file)
        img = cv2.imread(file)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img,size,img,interpolation=cv2.INTER_AREA)

        #特征提取的方法
        if fet_method == "lbp":
            hist = lbp_lbexactor.describe(image=img)
        elif fet_method == "cnn":
            hist = cv2.imread(file)
        else:
            img = np.reshape(img,(1,-1))[0]
            hist = img
        #print("hist:",hist)
        data.append(hist)
        #直接将图像作为训练数据
        #img = np.resize(img,(1,-1))[0]
        #train_data.append(img)
        label.append(CLASSES_NAMES.index( label_names[idx] ) )

    if fet_method == "pca" and MYPCA is None:
        data = pca(np.mat(data), n)

        #print("traindata:",np.mat(data).shape)
    elif fet_method == "pca" and MYPCA is not None:
        data = extr_fet_pca(data)
    return data, label
    pass


def pca(data, n=6):
    """
    使用pca提取图像的特征
    :param data: 输入的原书数据，n_samples x n_features
    :param label: 数据的标签，1 x n_samples
    :param n: 期望的每个样本的特征数
    :return: 提取特征后的数据，n_samples x n_features(提取后的特征)
    """

    X = np.array(data)

    """"""
    #PCA 使用随机SVD
    pca = PCA(n_components=n, svd_solver='randomized', whiten=True)  # PCA 使用随机SVD
    pca.fit(X)
    X_pca = pca.transform(X)
    global MYPCA
    if MYPCA is None:
        MYPCA = pca

    return X_pca


def extr_fet_pca(data, exactor=None):
    """
    使用pca提取图像的特征
    :param data: 输入的数据，shape: n_samples x n_features
    :param exactor: 训练好地PCA特征提取器，如果为None则使用全局的PCA特征提取器MYPCA，MYPCA会在生成训练数据的时候生成
    :return: 返回提取的特征，shape: n_samples x n_features(pca提取的特征)
    """
    if exactor == None:
        exactor = MYPCA

    if isinstance(exactor, PCA):
        print("pca test data")
        fets = exactor.transform(data)
        return fets




if __name__ == "__main__":
    pass
    #increase_handwrite_dataset()
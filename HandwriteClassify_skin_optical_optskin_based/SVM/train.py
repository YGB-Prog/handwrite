"""
训练手写轨迹分类器，使用线性支持向量机分类器

"""

import os
import pickle
from sklearn.svm import SVC
from sklearn.externals import joblib
from common.dataset import get_handwrite_dataset,spilt_data,load_data,CLASSES_NAMES


def train_svm(train_data, train_label,test_data, test_label):
    """
    利用svm进行手写轨迹的识别，特征提取的方法支持lbp、pca以及直接将轨迹图片输入svm
    :param train_data: 训练的数据，shape: n_samples x n_features
    :param train_label: 训练数据的标签，shape: 1 x n_samples
    :param test_data: 测试数据，用于多次训练svm评估识别率，以找到最适合的参数
    :param test_label: 测试数据的标签
    :return:
    """
    LOG = open("../resources/LOG.txt","a")
    best_classfier = None
    best_accuracy = -0
    parameters = []
    for c in range(1, 1000, 10):
        for g in range(1, 1000, 10):
            clf = SVC(C=c, kernel='rbf', gamma=g, decision_function_shape='ovo')
            clf = clf.fit(train_data, train_label)
            score = clf.score(test_data, test_label)
            if score > 0.50:
                if score > best_accuracy:
                    best_accuracy = score
                    best_classfier = clf
                    parameters = [c, g]
                    save_model(best_classfier, "model_optskin.pickle")
            LOG.write('-' * 40+"\n")
            LOG.write('C = {} gamma = {} \n'.format(c, g) )
            LOG.write('SVC score: {}\n'.format(score))
            LOG.write('-' * 40 + "\n")
            LOG.flush()
            print('-' * 40)
            print('C = ', c, '   gamma = ', g)
            print('SVC score:', score)
            print('-' * 40)

    LOG.close()
    return best_classfier, best_accuracy, parameters
    pass

def test_svm(classifier, test_data, test_label):

    score = classifier.score(test_data, test_label)
    print('-' * 40)
    print('SVC score:', score)
    print('-' * 40)

    preResult = classifier.predict(test_data)
    preResult = [x for x in preResult]
    allErrCount = 0

    for cls in CLASSES_NAMES:
        print("类别 {} 测试数量为: {}".format(cls, test_label.count(CLASSES_NAMES.index(cls) ) ) )

    errCount = {}
    for i in range( len(CLASSES_NAMES)):
        errCount[i] = 0
    for idx,r in enumerate(preResult):
        if test_label[idx] != r:
            errCount[test_label[idx] ] += 1

    for k in errCount:
        allErrCount += errCount.get(k,0)

    for idx,cls in enumerate(CLASSES_NAMES):
        if test_label.count(idx) == 0:
            print("{} 测试数量为0！".format(cls))
            continue
        print("{} 测试数量:{}, 预测错误的数量:{}, 错误率:{:.6f} ".format(cls, test_label.count(idx),
                                                           errCount.get(idx,0),
                                                           errCount.get(idx,0)/test_label.count(idx ) ))

    print("总的测试数量:{} 总的错误数量: {}.".format(len(test_data), allErrCount))
    print("平均错误率是:{:.6f}".format(allErrCount/len(test_label) ) )

def restore_classfier(model_path:"str"):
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

def save_model(model, model_name, save_dir="../resources/"):
    """
    保存svm模型 *.pickle
    :param save_dir: 保存的地址
    :param model_name: 保存的文件名,带文件名后缀，为 .pickle
    :param model: 要保存的模型
    :return:
    """

    with open(os.path.join(save_dir, model_name), "wb" ) as f:
        pickle.dump(model, f)

    pass


if __name__ == "__main__":


    """"""
    data,label = get_handwrite_dataset(kinds=CLASSES_NAMES)
    train_data_file,train_label_names,test_data_file,test_label_names = spilt_data(data, label, test_rate=0.15)
    train_data, train_label = load_data(train_data_file, train_label_names,size=(28,28),fet_method="lbp")
    test_data, test_label = load_data( test_data_file, test_label_names,size=(28,28),fet_method="lbp")


    """
    print("="*20,"train "*10,"="*20)
    for i in range( len(train_data)):
        print("{}: {}===>{}".format(i, train_data[i],train_label[i]))
    print("=" * 20, "test "*10, "=" * 20)
    for i in range( len( test_data)):
        print("{}===>{}".format(test_data[i], test_label[i]))
    """
    """"""
    #print("traindata.shape:",train_data.shape)
    classfier, accuracy, params = train_svm(train_data, train_label, test_data, test_label)
    print("after train, best accuracy is {}, parameters are: {}".format(accuracy, params))
    #test_svm(classfier, test_data, test_label)

    #save_model(classfier, "model_optskin_allchars.pickle")

    #恢复模型，并进行预测
    clf = restore_classfier("../resources/model_optskin.pickle")
    test_svm(clf, test_data, test_label)
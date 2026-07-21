import os

if __name__ == '__main__':
    path = "D:/Study/ML&CV/my_projects/Faster_Rcnn_finger_detect/data/VOCdevkit2007/VOC2007/"
    dataAnnotated = os.listdir(path + '/Annotations')
    dataNum = len(dataAnnotated)  # 数据集数量

    ftest = open(path + 'ImageSets/Main/test.txt', 'w')  # 测试集
    ftrain = open(path + 'ImageSets/Main/train.txt', 'w')  # 训练集
    ftrainval = open(path + 'ImageSets/Main/trainval.txt', 'w')  # 训练验证集
    fval = open(path + 'ImageSets/Main/val.txt', 'w')  # 验证集
    testScale = 0.5  # 测试集占总数据集的比例
    trainScale = 0.5  # 训练集占训练验证集的比例

    i = 1
    testNum = int(dataNum * testScale)  # 测试集的数量
    trainNum = int((dataNum - testNum) * trainScale)  # 训练集的数量

    for name in dataAnnotated:
        if i <= testNum:
            ftest.write(name[0:6] + "\n")
        elif i <= testNum + trainNum:
            ftrain.write(name[0:6] + "\n")
            ftrainval.write(name[0:6] + "\n")
        else:
            fval.write(name[0:6] + "\n")
            ftrainval.write(name[0:6] + "\n")
        i += 1
    ftrain.close()
    ftrainval.close()
    fval.close()
    ftest.close()
    print('done!')


from skimage import feature
import numpy as np

class LocalBinaryPattern:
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
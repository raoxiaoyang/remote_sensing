import numpy as np
import scipy.io as sio
import os
from sklearn.decomposition import PCA
from operator import truediv
from utils import read_mat

def applyPCA(X, numComponents=75):
    newX = np.reshape(X, (-1, X.shape[2]))  # 3->2
    pca = PCA(n_components=numComponents, whiten=True)  # 75 个主成分，标准化
    newX = pca.fit_transform(newX)  # 降维
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))    # 2—>3
    return newX

def padWithZeros(X, margin=2):
    # 边缘零填充
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX

def createImageCubes(X, windowSize=5):
    # 将原始数据提取为一个个块 Cube，windowsize 必须是奇数
    # 采用滑动窗口，每次滑动 1 个 pixel，因此 cube 之间有重叠的部分
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]), dtype=np.float32)
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchIndex = patchIndex + 1
    return patchesData

def loadData(name):
    data_path = 'HSI_datasets'
    if name == 'IP':
        data = sio.loadmat(os.path.join(data_path, 'Indian_pines_corrected.mat'))['indian_pines_corrected']
    elif name == 'SA':
        data = sio.loadmat(os.path.join(data_path, 'Salinas_corrected.mat'))['salinas_corrected']
    elif name == 'PU':
        data = sio.loadmat(os.path.join(data_path, 'PaviaU.mat'))['paviaU']
    elif name == 'xuzhou':
        data = sio.loadmat(os.path.join(data_path, 'xuzhou.mat'))['xuzhou']
    elif name == 'Trento':
        data = sio.loadmat(os.path.join(data_path, 'Trento_HSI.mat'))['HSI_Trento']
    return data


def feature_normalize(data):
    mu = np.mean(data,axis=0)
    std = np.std(data,axis=0)
    return truediv((data - mu),std) # /在python3 python2有所不同，因此用 truediv

def Preprocess(XPath, dataset, Windowsize=25, Patch_channel=15):
    X = loadData(dataset)
    X = applyPCA(X, numComponents=Patch_channel)
    X = createImageCubes(X, windowSize=Windowsize)
    X = feature_normalize(X)
    np.save(XPath, X)


def load_label(dataset_name, n_sp=1000):
    if dataset_name=='IP':
        label_path='HSI_datasets/Indian_pines_gt.mat'
    elif dataset_name=='SA':
        label_path='HSI_datasets/Salinas_gt.mat'
    elif dataset_name=='PU':
        label_path='HSI_datasets/PaviaU_gt.mat'
    elif dataset_name=='xuzhou':
        label_path='HSI_datasets/xuzhou_gt.mat'
    elif dataset_name=='Trento':
        label_path='HSI_datasets/Trento_gt.mat'

    # tmp = read_mat(label_path)

    label=read_mat(label_path).astype(np.int32)-1

    label=label.reshape(-1)
    labeled_ids=np.where(label>=0)[0]
    label_gt=label[labeled_ids]

    #read sp seg res
    sp_map=read_mat(f'sp_seg_map/{dataset_name}_sp_map_{n_sp}.mat').astype(np.int32)

    #labeled pixel in which superpixel
    sp_map=sp_map.reshape(-1)
    labeled_p_in_sp=sp_map[labeled_ids]

    return label, label_gt, labeled_p_in_sp
import numpy as np
from skimage.measure import regionprops
from skimage.segmentation import slic, mark_boundaries, find_boundaries
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.preprocessing import scale, minmax_scale, normalize, StandardScaler
from torch.utils.data import Dataset
from imgprocess import Processor
from osgeo import gdal

from scipy.io import loadmat, savemat
from matplotlib import cm
import matplotlib as mpl
from sklearn.neighbors import kneighbors_graph
import networkx as nx
import cv2
import typing
import copy
import torch

# 将 HSI 转化到 n_superpixel 个超像素
def HSI_to_superpixels(img, n_superpixels, is_show_superpixel=False):
    superpixel_label = slic(img, n_segments=n_superpixels, compactness=10,  convert2lab=False,
                            enforce_connectivity=True, min_size_factor=0.3, max_size_factor=2, slic_zero=False, start_label=0)
    if is_show_superpixel:
        show_superpixel(superpixel_label, img)
    return superpixel_label


def show_superpixel(label, x=None, savepath='superpixels.pdf'):
    color = (162 / 255, 169 / 255, 175 / 255)
    n_row, n_col, n_band = x.shape
    if x is not None:
        x = minmax_scale(x.reshape(n_row * n_col, n_band)).reshape(n_row, n_col, n_band)
        mask = mark_boundaries(x, label, color=(1, 1, 0), mode='subpixel')
    else:
        mask_boundary = find_boundaries(label, mode='subpixel')
        mask = np.ones((n_row, n_col, 3))
        mask[mask_boundary] = color
    fig = plt.figure()
    plt.imshow(mask)
    plt.axis('off')
    plt.tight_layout()
    fig.savefig(savepath, format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()


def create_association_mat(superpixel_labels):
    labels = np.unique(superpixel_labels)
    # print(labels)
    n_labels = labels.shape[0]
    n_pixels = superpixel_labels.shape[0] * superpixel_labels.shape[1]
    association_mat = np.zeros((n_pixels, n_labels))
    superpixel_labels_ = superpixel_labels.reshape(-1)
    for i, label in enumerate(labels):
        association_mat[np.where(label == superpixel_labels_), i] = 1
    return association_mat


def create_spixel_graph(source_img, superpixel_labels, neighbors):
    s = source_img.reshape((-1, source_img.shape[-1]))
    a = create_association_mat(superpixel_labels)
    # t = superpixel_labels.reshape(-1)
    mean_fea = np.matmul(a.T, s)
    regions = regionprops(superpixel_labels + 1)
    n_labels = np.unique(superpixel_labels).shape[0]
    center_indx = np.zeros((n_labels, 2))
    for i, props in enumerate(regions):
        center_indx[i, :] = props.centroid  # centroid coordinates
    ss_fea = np.concatenate((mean_fea, center_indx), axis=1)
    ss_fea = minmax_scale(ss_fea)
    try:
        adj = kneighbors_graph(ss_fea, n_neighbors=neighbors, mode='distance', include_self=False).toarray()
    except:
        adj = kneighbors_graph(ss_fea, n_neighbors=np.unique(superpixel_labels).shape[0] // 2, mode='distance', include_self=False).toarray()

    # # # show initial graph
    # import matplotlib.pyplot as plt
    # adj_ = np.copy(adj)
    # adj_[np.where(adj != 0)] = 1
    # plt.imshow(adj_, cmap='hot')
    # plt.show()

    # # auto calculate gamma in Gaussian kernel
    X_var = ss_fea.var()
    gamma = 1.0 / (ss_fea.shape[1] * X_var) if X_var != 0 else 1.0
    adj[np.where(adj != 0)] = np.exp(-np.power(adj[np.where(adj != 0)], 2) * gamma)

    # adj = euclidean_dist(ss_fea, ss_fea).numpy()
    # adj = np.exp(-np.power(adj, 2) * gamma)
    np.fill_diagonal(adj, 0)

    # show_graph(adj, center_indx)
    # 从superpixel_labels生成超像素的拓扑图
    # g = graph.RAG(superpixel_labels)
    # sadj = np.array(nx.linalg.adjacency_matrix(g).todense())
    # sadj = sadj + np.eye(sadj.shape[0])
    return adj, None, center_indx
    # return adj, center_indx



class HSIDataset(Dataset):
    def __init__(self, dataset, image_path, gt_path, clip=None, seg_path: str = None, neighbors=50, patch_size=7, n_superpixels=500, pca=True,
                 pca_dim=8):

        self.dataset = dataset
        self.n_superpixels = n_superpixels
        self.name = image_path.split('/')[-1].split('.')[0]
        self.neighbors = neighbors
        p = Processor()
        img, gt = p.prepare_data(image_path, gt_path)
        img_copy = copy.deepcopy(img)
        n_row_org, n_col_org, n_band_org = img.shape
        if clip is not None:  # 裁剪数据集
            img = img[clip[0][0]:clip[0][1], clip[1][0]:clip[1][1], :]
            gt = gt[clip[0][0]:clip[0][1], clip[1][0]:clip[1][1]]
        self.img = img
        self.gt = gt
        self.gt = p.standardize_label(self.gt)
        n_row, n_col, n_band = img.shape

        scaler = StandardScaler()
        img = scaler.fit_transform(img.reshape(-1, n_band))

        if pca:
            pca = PCA(n_components=pca_dim)
            img = pca.fit_transform(img).reshape(n_row, n_col, -1)

        if seg_path is not None:
            if seg_path.endswith('.mat'):
                self.sp_labels = loadmat(seg_path)['labels']
            elif seg_path.endswith('.tif'):
                tif_file = gdal.Open(seg_path)
                self.sp_labels = tif_file.GetRasterBand(1).ReadAsArray(0, 0, n_col_org,
                                                                       n_row_org)  # .reshape(1, n_row, n_col)

            if clip is not None:
                self.sp_labels = self.sp_labels[clip[0][0]:clip[0][1], clip[1][0]:clip[1][1]]
            self.sp_labels = p.standardize_label(self.sp_labels)

        else:
            self.sp_labels = HSI_to_superpixels(img, n_superpixels=self.n_superpixels, is_show_superpixel=False)

        show_superpixel(self.sp_labels, img_copy[:, :, :3],
                        'result/' + self.name + '.pdf')  # 需要特定通道在第三维上修改，如img[:, :, (10, 20, 30)]

        self.association_mat = create_association_mat(self.sp_labels)
        self.sp_graph, self.sadj, self.sp_centroid = create_spixel_graph(img, self.sp_labels, self.neighbors)

        n_sp = self.sp_graph.shape[0]
        sp_graph = np.where(self.sp_graph != 0, 1, 0)
        np.save(f"./sp_adj/{self.dataset}_sp_adj_{neighbors}_{n_sp}.npy", sp_graph)

        savemat(f"./sp_seg_map/{self.dataset}_sp_map_{neighbors}_{n_sp}.mat", {self.dataset : self.sp_labels})

        #         # x_patches, y_ = p.get_HSI_patches_rw(img, gt, (patch_size, patch_size), is_indix=False, is_labeled=True)

        # # y = p.standardize_label(y_)     # 标签重新标成0~n
        # for i in np.unique(self.gt):
        #     print('class: {:02d}, samples: {}'.format(i, np.nonzero(self.gt == i)[0].shape[0]))
        # self.n_classes = np.unique(self.gt).shape[0] - 1  # 去掉背景0

        # self.patch_sp_features = extract_superpixel_features(img, self.sp_labels, mode='center_patch',
        #                                                      patch_size=patch_size)  # 取patch的超像素特征
        # self.sp_features = extract_superpixel_features(img, self.sp_labels, mode='mean_std_geo')  # 取像素平均的超像素特征
        # self.labels = get_sp_labels(self.sp_labels, self.gt)

        # self.association_mat = torch.from_numpy(self.association_mat).type(torch.FloatTensor)
        # self.association_mat_copy = self.association_mat[:]  # 保存一个副本
        # self.sp_graph = torch.from_numpy(self.sp_graph).type(torch.FloatTensor)
        # # self.sadj = torch.from_numpy(self.sadj).type(torch.FloatTensor)
        # self.patch_sp_features = torch.from_numpy(self.patch_sp_features).type(torch.FloatTensor)
        # self.sp_features = torch.from_numpy(self.sp_features).type(torch.FloatTensor)
        # self.img = torch.from_numpy(img.transpose(2, 0, 1)).type(torch.FloatTensor)

    def remove_background(self):  # 去掉超像素标签为0的超像素，以防干扰
        non_zero_idx = np.nonzero(self.labels)[0]
        self.association_mat = self.association_mat[:, non_zero_idx]
        self.sp_graph = self.sp_graph[non_zero_idx, :][:, non_zero_idx]
        # self.sadj = self.sadj[non_zero_idx, :][:, non_zero_idx]
        self.patch_sp_features = self.patch_sp_features[non_zero_idx, :]
        self.sp_features = self.sp_features[non_zero_idx, :]

    def recover_background(self, sp_pred):
        if isinstance(sp_pred, torch.Tensor):
            sp_pred = sp_pred.detach().cpu().numpy()
        non_zero_idx = np.nonzero(self.labels)[0]
        sp_pred_full = np.zeros_like(self.labels)
        sp_pred_full[non_zero_idx] = sp_pred
        self.association_mat = self.association_mat_copy
        return sp_pred_full

    def __getitem__(self, idx):
        x1 = self.patch_sp_features[idx]
        x2 = self.sp_features[idx]
        return x1, x2

    def __len__(self):
        return self.sp_features.shape[0]

    def __str__(self) -> str:
        string = '-----------------------------------------------------\n'
        string += '| Dataset: {}\n'.format(self.name)
        string += '-----------------------------------------------------\n'
        string += '| Number of real sps\t: {}\n'.format(np.where(self.sp_labels != 0)[0].shape[0])
        string += '| Number of superpixels\t: {}\n'.format(self.sp_features.shape[0])
        string += '| Number of classes\t: {}\n'.format(self.n_classes)
        string += '| Patch feature (sp)\t: {}\n'.format(self.patch_sp_features.shape)
        string += '| Px_mean feature (sp)\t: {}\n'.format(self.sp_features.shape)
        string += '-----------------------------------------------------\n'
        return string

    def __repr__(self) -> str:
        return self.__str__()
    

dic = {
    "SA": {
        "dataset": "SA",
        "image_path": "./HSI_datasets/Salinas_corrected.mat",
        "gt_path": "./HSI_datasets/Salinas_gt.mat",
           },
    "IP": {
        "dataset": "IP",
        "image_path": "./HSI_datasets/Indian_pines_corrected.mat",
        "gt_path": "./HSI_datasets/Indian_pines_gt.mat",
           },
    "PU": {
        "dataset": "PU",
        "image_path": "./HSI_datasets/PaviaU.mat",
        "gt_path": "./HSI_datasets/PaviaU_gt.mat",
           },
    "trento": {
        "dataset": "Trento",
        "image_path": "./HSI_datasets/Trento_HSI.mat",
        "gt_path": "./HSI_datasets/Trento_gt.mat",
           },
    "xuzhou": {
        "dataset": "xuzhou",
        "image_path": "./HSI_datasets/xuzhou.mat",
        "gt_path": "./HSI_datasets/xuzhou_gt.mat",
           }
}


if __name__ == '__main__':
    # dataset = HSIDataset("SA", "./HSI_datasets/Salinas.mat", "./HSI_datasets/Salinas_gt.mat", None, None, patch_size=7,
    #                      n_superpixels=1800)
    for name in ["SA", "IP", "PU", "trento", "xuzhou"]:

        dataname = dic[name]["dataset"]
        image_path = dic[name]["image_path"]
        gt_path = dic[name]["gt_path"]
        
        for n_neigh in [10,20,30,40,50,60]:
            for n_sp in [500, 1000, 2000, 3000, 4000, 5000]:
                dataset = HSIDataset(dataname, image_path, gt_path, None, None, neighbors=n_neigh, patch_size=7,
                                    n_superpixels=n_sp)
    # print(dataset)
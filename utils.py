import torch
from torch_clustering import PyTorchKMeans
from torch.utils.data.dataset import Dataset
import random
import numpy as np
from cal_metric import full_metric
import scipy.sparse as sp
import scipy.io as sio
from sklearn import cluster
from sklearn.preprocessing import normalize
from scipy.sparse.linalg import svds
from munkres import Munkres
from sklearn import metrics
from sklearn.metrics import confusion_matrix, cohen_kappa_score, accuracy_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import sys

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class AEDataset(Dataset):
    def __init__(self, Datapath, transform):
        self.Datalist = np.load(Datapath)
        self.transform = transform

    def __getitem__(self, index):
        Data = self.transform(self.Datalist[index].astype('float64'))
        Data = Data.view(1, Data.shape[0], Data.shape[1], Data.shape[2])
        return Data

    def __len__(self):
        return len(self.Datalist)


def read_mat(filename):
    mat = sio.loadmat(filename)
    keys = [k for k in mat.keys() if k != '__version__' and k != '__header__' and k != '__globals__']
    arr = mat[keys[0]]
    return arr


def latent_loss(z_mean, z_stddev):
    mean_sq = z_mean * z_mean
    stddev_sq = z_stddev * z_stddev
    return 0.5 * torch.mean(mean_sq + stddev_sq - torch.log(stddev_sq) - 1)


def my_clustering_gpu(feature, true_labels, cluster_num, labeled_p_in_sp):
    kmeans = PyTorchKMeans(metric='euclidean', init='k-means++', n_clusters=cluster_num, n_init=15, verbose=False)
    predict_labels = kmeans.fit_predict(feature)    # 聚类并返回每个样本的聚类标签
    center = kmeans.cluster_centers_    # 获得聚类中心
    dis=torch.cdist(feature, center, p=2)   # 每个样本到聚类中心的距离
    dis=dis.cpu()
    predict_labels = predict_labels.cpu().numpy()
    pixel_pred = predict_labels[labeled_p_in_sp]    # 提取标记像素的预测标签
    OA, AA, KAPPA, NMI, ARI, F1, PRECISION, RECALL, PURITY = full_metric(true_labels, pixel_pred, is_refined=False)
    return 100*OA, 100*AA, 100*KAPPA, 100*NMI, 100*ARI, 100*F1, 100*PRECISION, 100*RECALL, 100*PURITY, predict_labels, dis

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def process_adj(adj, norm='sym', renorm=True):
    # adj: numpy dense matrix
    adj = adj-np.diag(np.diag(adj)) # 去除对角线上的自连接
    adj = sp.csr_matrix(adj)
    adj.eliminate_zeros()
    adj = sp.coo_matrix(adj)    # 转化到稀疏矩阵，COO 坐标式
    # 看是否需要自连接
    if renorm:
        adj = adj + sp.eye(adj.shape[0])
    # degree vector
    rowsum = np.array(adj.sum(1))   # 计算每个节点的度
    if norm == 'sym':   # 对称归一化
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
        adj_normalized = adj.dot(degree_mat_inv_sqrt).transpose().dot(
            degree_mat_inv_sqrt).tocoo()
    elif norm == 'left':    # 左归一化
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -1.).flatten())
        adj_normalized = degree_mat_inv_sqrt.dot(adj).tocoo()
    adj_normalized = sparse_mx_to_torch_sparse_tensor(adj_normalized)
    return adj_normalized

def random_sample_pixel_from_sp(p_in_sp_list, cnn_encoding): # 论文中的 PSA
    sampled_encoding=[]
    n_sp=len(p_in_sp_list)
    for i in range(n_sp):
        ids=p_in_sp_list[i]
        sampled_idx=int(np.random.choice(ids, size=1))  # 随机采样一个像素
        sampled_encoding.append(cnn_encoding[sampled_idx,:]*len(ids))   # TODO:为什么×len
    sampled_encoding=np.stack(sampled_encoding, axis=0)
    return sampled_encoding


def cluster_acc(y_true, y_pre):
    """
    Calculate clustering accuracy.
    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    # Return
        accuracy, in [0,1]
    """
    Label1 = np.unique(y_true)
    nClass1 = len(Label1)
    Label2 = np.unique(y_pre)
    nClass2 = len(Label2)
    nClass = np.maximum(nClass1, nClass2)
    G = np.zeros((nClass, nClass))
    for i in range(nClass1):
        ind_cla1 = y_true == Label1[i]
        ind_cla1 = ind_cla1.astype(float)
        for j in range(nClass2):
            ind_cla2 = y_pre == Label2[j]
            ind_cla2 = ind_cla2.astype(float)
            G[i, j] = np.sum(ind_cla2 * ind_cla1)
    m = Munkres()
    index = m.compute(-G.T)
    index = np.array(index)
    c = index[:, 1]
    y_best = np.zeros(y_pre.shape)
    for i in range(nClass2):
        y_best[y_pre == Label2[i]] = Label1[c[i]]

    err_x = np.sum(y_true[:] != y_best[:])
    missrate = err_x.astype(float) / (y_true.shape[0])
    acc = 1. - missrate
    return acc

def thrC(C, alpha):
    if alpha < 1:
        N = C.shape[1]
        Cp = np.zeros((N, N))
        S = np.abs(np.sort(-np.abs(C), axis=0))
        Ind = np.argsort(-np.abs(C), axis=0)
        for i in range(N):
            cL1 = np.sum(S[:, i]).astype(float)
            stop = False
            csum = 0
            t = 0
            while (stop == False):
                csum = csum + S[t, i]
                if csum > alpha * cL1:
                    stop = True
                    Cp[Ind[0:t + 1, i], i] = C[Ind[0:t + 1, i], i]
                t = t + 1
    else:
        Cp = C

    return Cp


def post_proC(C, K, d, ro):
    # C: coefficient matrix, K: number of clusters, d: dimension of each subspace
    n = C.shape[0]
    C = 0.5 * (C + C.T)
    # warnings.warn("the line C = C - np.diag(np.diag(C)) + np.eye(n, n) comment")
    # C = C - np.diag(np.diag(C)) + np.eye(n, n)  # good for coil20, bad for orl
    r = min(d*K + 1, C.shape[0]-1)
    U, S, _ = svds(C, r, v0=np.ones(n))
    U = U[:, ::-1]
    S = np.sqrt(S[::-1])
    S = np.diag(S)
    U = U.dot(S)
    U = normalize(U, norm='l2', axis=1)
    Z = U.dot(U.T)
    Z = Z * (Z > 0)
    L = np.abs(Z ** ro)
    L = L / L.max()
    L = 0.5 * (L + L.T)
    spectral = cluster.SpectralClustering(n_clusters=K, eigen_solver='arpack', affinity='precomputed',
                                         assign_labels='discretize', random_state=22)
    spectral.fit(L)
    grp = spectral.fit_predict(L)
    return grp, L

def spectral_clustering(C, K, d, alpha, ro):
    C = thrC(C, alpha)
    y, _ = post_proC(C, K, d, ro)
    return y


def best_map(L1, L2):
    # L1 should be the groundtruth labels and L2 should be the clustering labels we got
    Label1 = np.unique(L1)
    nClass1 = len(Label1)
    Label2 = np.unique(L2)
    nClass2 = len(Label2)
    nClass = np.maximum(nClass1, nClass2)
    G = np.zeros((nClass, nClass))
    for i in range(nClass1):
        ind_cla1 = L1 == Label1[i]
        ind_cla1 = ind_cla1.astype(float)
        for j in range(nClass2):
            ind_cla2 = L2 == Label2[j]
            ind_cla2 = ind_cla2.astype(float)
            G[i, j] = np.sum(ind_cla2 * ind_cla1)
    m = Munkres()
    index = m.compute(-G.T)
    index = np.array(index)
    c = index[:, 1]
    newL2 = np.zeros(L2.shape)
    for i in range(nClass2):
        newL2[L2 == Label2[i]] = Label1[c[i]]
    return newL2


def err_rate(gt_s, s):
    c_x = best_map(gt_s, s)
    err_x = np.sum(gt_s[:] != c_x[:])
    missrate = err_x.astype(float) / (gt_s.shape[0])
    NMI = metrics.normalized_mutual_info_score(gt_s, c_x)

    purity = 0
    N = gt_s.shape[0]
    Label1 = np.unique(gt_s)
    nClass1 = len(Label1)
    Label2 = np.unique(c_x)
    nClass2 = len(Label2)
    nClass = np.maximum(nClass1, nClass2)
    for label in Label2:
        tempc = [i for i in range(N) if s[i] == label]
        hist, bin_edges = np.histogram(gt_s[tempc], Label1)
        purity += max([np.max(hist), len(tempc) - np.sum(hist)])
    purity /= N
    return missrate, NMI, purity



def purity_score(y_true, y_pred):
    """Purity score
        Args:
            y_true(np.ndarray): n*1 matrix Ground truth labels
            y_pred(np.ndarray): n*1 matrix Predicted clusters

        Returns:
            float: Purity score
    """
    # matrix which will hold the majority-voted labels
    y_voted_labels = np.zeros(y_true.shape)
    # Ordering labels
    ## Labels might be missing e.g with set like 0,2 where 1 is missing
    ## First find the unique labels, then map the labels to an ordered set
    ## 0,2 should become 0,1
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true==labels[k]] = ordered_labels[k]
    # Update unique labels
    labels = np.unique(y_true)
    # We set the number of bins to be n_classes+2 so that 
    # we count the actual occurence of classes between two consecutive bins
    # the bigger being excluded [bin_i, bin_i+1[
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred==cluster], bins=bins)
        # Find the most present label in the cluster
        winner = np.argmax(hist)
        y_voted_labels[y_pred==cluster] = winner

    return accuracy_score(y_true, y_voted_labels)

def Hungarian(A):
    _, col_ind = linear_sum_assignment(A)
    # Cost can be found as A[row_ind, col_ind].sum()
    return col_ind
def BestMap(L1, L2):
    L1 = L1.flatten(order='F').astype(float)
    L2 = L2.flatten(order='F').astype(float)
    if L1.size != L2.size:
        sys.exit('size(L1) must == size(L2)')
    Label1 = np.unique(L1)
    nClass1 = Label1.size
    Label2 = np.unique(L2)
    nClass2 = Label2.size
    nClass = max(nClass1, nClass2)

    # For Hungarian - Label2 are Workers, Label1 are Tasks.
    G = np.zeros([nClass, nClass]).astype(float)
    for i in range(0, nClass2):
        for j in range(0, nClass1):
            G[i, j] = np.sum(np.logical_and(L2 == Label2[i], L1 == Label1[j]))

    c = Hungarian(-G)
    newL2 = np.zeros(L2.shape)
    for i in range(0, nClass2):
        newL2[L2 == Label2[i]] = Label1[c[i]]

    # ori2mapped=[0]*nClass
    # for i in range(0, nClass2):
    #     newL2[L2 == Label2[i]] = Label1[c[i]]
    #     ori_label=int(Label2[i])
    #     mapped_label=int(Label1[c[i]])
    #     ori2mapped[ori_label]=mapped_label
    # ori2mapped=np.array(ori2mapped, dtype=np.int32)

    return newL2
def cal_f_p_r(T, H):
    #T: label_gt
    #H: label_predict
    N = len(T)
    numT = 0
    numH = 0
    numI = 0
    for n in range(N):
        Tn = T[n+1:]==T[n]
        Hn = H[n+1:]==H[n]
        numT += Tn.sum()
        numH += Hn.sum()
        numI += (Tn*Hn).sum()

    if numH > 0:
        p = numI / numH
    if numT > 0:
        r = numI / numT
    if (p+r) == 0:
        f = 0
    else:
        f = 2 * p * r / (p + r)

    return f, p, r

def full_metric(label_gt, label_predict, is_refined=False):
    if not is_refined:
        label_predict=BestMap(label_gt, label_predict)
    M=confusion_matrix(label_gt, label_predict) #M[i,j]表示真实i类，预测j类的样本个数
    OA=np.sum(np.diagonal(M))/np.sum(M)
    AA=np.mean(np.diagonal(M)/np.sum(M, axis=1))
    KAPPA=cohen_kappa_score(label_gt, label_predict)
    NMI=metrics.normalized_mutual_info_score(label_gt, label_predict)
    ARI=adjusted_rand_score(label_gt, label_predict)
    F1, PRECISION, RECALL=cal_f_p_r(label_gt, label_predict)
    PURITY=purity_score(label_gt, label_predict)
    return  OA, AA, KAPPA, NMI, ARI, F1, PRECISION, RECALL, PURITY








def visualization(points, shape, true, pred, save_path=None):
    color_tabel = np.array([[0, 0, 0],
                                [56, 108, 53], [228, 55, 38], [230, 240, 85], [170, 228, 49],
                                [147, 75, 48], [0, 204, 0], ])
    color_tabel = color_tabel / 255.0
    fig_true = np.zeros((shape[0], shape[1], 3))
    fig_pred = np.zeros((shape[0], shape[1], 3))
    colors_true = [color_tabel[true[i]] for i in range(true.shape[0])]
    colors_pred = [color_tabel[pred[i]] for i in range(pred.shape[0])]
    fig_true[points] = colors_true
    fig_pred[points] = colors_pred
    plt.figure(figsize=(10, 7))
    ax1 = plt.subplot(1, 2, 1)
    ax1.imshow(fig_true)
    ax1.set_title('true')
    ax1.axis('off')
    ax2 = plt.subplot(1, 2, 2)
    ax2.imshow(fig_pred)
    ax2.set_title('predict')
    ax2.axis('off')
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print('### Save figure in {}. ###'.format(save_path))






def sinkhorn_torch(pred, lambdas, row, col):
    """
    Sinkhorn algorithm implementation using pure PyTorch.
    
    Args:
        pred (Tensor): Shape [num_node, num_class]
        lambdas (Tensor or float): Scaling factor
        row (Tensor): Row constraints, shape [num_node]
        col (Tensor): Column constraints, shape [num_class]
    
    Returns:
        target (Tensor): Shape [num_node, num_class]
    """
    # 1. 幂运算
    p = torch.pow(pred, lambdas)
    
    # 2. 初始化 u, v

    u = torch.ones_like(row)
    v = torch.ones_like(col)
    
    # 3. 迭代循环
    for _ in range(1000):
        p_v = torch.matmul(p, v)
        u = row * torch.pow(p_v, -1)
        u = torch.where(torch.isinf(u), torch.tensor(-9e-15, device=u.device, dtype=u.dtype), u)

     
        u_p = torch.matmul(u, p)
        v = col * torch.pow(u_p, -1)
        v = torch.where(torch.isinf(v), torch.tensor(-9e-15, device=v.device, dtype=v.dtype), v)

    # 4. 最后一次更新 u (循环外)
    u = row * torch.pow(torch.matmul(p, v), -1)

    # 5. 计算 Target
    target = u.unsqueeze(1) * p * v.unsqueeze(0)
    
    return target
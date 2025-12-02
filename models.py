import torch
import math
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_clustering import PyTorchKMeans
from loss import  DSCLoss, RankingLoss 
from typing import Optional

class KMeans(nn.Module):
    def __init__(self, feature, n_clusters, device):
        super(KMeans, self).__init__()
        self.device = device
        self.feature = feature
        self.kmeans = PyTorchKMeans(metric='euclidean', init='k-means++', n_clusters=n_clusters, n_init=15, verbose=False)
        self.predict_labels = self.kmeans.fit_predict(feature)    # 聚类并返回每个样本的聚类标签
        self.center = self.kmeans.cluster_centers_    # 获得聚类中心
        self.to(self.device)


class DualIGAE(nn.Module):
    def __init__(self, gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, proj_n, n_input, n_samples, n_classes, device, dropout=0.1):
        super(DualIGAE, self).__init__()
        self.device = device
        self.dropout = dropout
        self.n_samples = n_samples
        self.n_classes = n_classes
        self.encoder1 = IGAE_encoder(
            gae_n_enc_1=gae_n_enc_1,
            gae_n_enc_2=gae_n_enc_2,
            gae_n_enc_3=gae_n_enc_3,
            n_input=n_input
        )
        self.encoder2 = IGAE_encoder(
            gae_n_enc_1=gae_n_enc_1,
            gae_n_enc_2=gae_n_enc_2,
            gae_n_enc_3=gae_n_enc_3,
            n_input=n_input
        )
        self.decoder1 = IGAE_decoder(
            gae_n_dec_1=gae_n_dec_1,
            gae_n_dec_2=gae_n_dec_2,
            gae_n_dec_3=gae_n_dec_3,
            n_input=n_input
        )
        self.decoder2 = IGAE_decoder(
            gae_n_dec_1=gae_n_dec_1,
            gae_n_dec_2=gae_n_dec_2,
            gae_n_dec_3=gae_n_dec_3,
            n_input=n_input
        )
        self.self_expression1 = SelfExpression(n_samples)
        self.self_expression2 = SelfExpression(n_samples)

        self.centers = None

        self.dscloss = DSCLoss()

        self.ranking_loss = RankingLoss()
        self.to(self.device)


    def update_cluster_center(self, centers):
        self.centers = centers.to(self.device)

    def forward(self, x, adj):
        z1, z1_adj = self.encoder1(x, adj)
        z1_recon = self.self_expression1(z1)
        x1_recon, x1_adj = self.decoder1(z1_recon, adj)
        adj_1 = z1_adj + x1_adj
        
        z2, z2_adj = self.encoder2(x, adj)
        z2_recon = self.self_expression2(z2)
        x2_recon, x2_adj = self.decoder2(z2_recon, adj)
        adj_2 = z2_adj + x2_adj

        Z = (z1 + z2)/2

        return z1, z1_recon, x1_recon, adj_1, z2, z2_recon, x2_recon, adj_2, Z

    
    def eval_forward(self, x, adj):
        z1, z1_adj = self.encoder1(x, adj)
        z2, z2_adj = self.encoder2(x, adj)

        Z = (z1 + z2)/2
        return Z



    def loss_fn(self, x, z1, z1_recon, x1_recon, c1, z2, z2_recon, x2_recon, c2, weight_coef, weight_selfExp, weight_con, lambda1, lambda2, neg, lambda4, k, theta ):
        loss_dsc = self.dscloss(x, x1_recon, z1, z1_recon, self.self_expression1.Coefficient, x2_recon, z2, z2_recon, self.self_expression2.Coefficient, weight_coef, weight_selfExp)
        loss_dis1, simz1, ranking_z1, ranking_z_cut1, psim1, psim_cut1 = self.ranking_loss(c1, c2, self.self_expression1.Coefficient, lambda1, lambda2, neg, lambda4, k, theta)
        loss_dis2, simz2, ranking_z2, ranking_z_cut2, psim2, psim_cut2 = self.ranking_loss(c1, c2, self.self_expression2.Coefficient, lambda1, lambda2, neg, lambda4, k, theta)
        loss_dis = loss_dis1 
        return loss_dsc, loss_dis



class ClusterAssignment(nn.Module):
    def __init__(
        self,
        cluster_number: int,
        embedding_dimension: int,
        alpha: float = 1.0,
        cluster_centers: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Module to handle the soft assignment, for a description see in 3.1.1. in Xie/Girshick/Farhadi,
        where the Student's t-distribution is used measure similarity between feature vector and each
        cluster centroid.

        :param cluster_number: number of clusters
        :param embedding_dimension: embedding dimension of feature vectors
        :param alpha: parameter representing the degrees of freedom in the t-distribution, default 1.0
        :param cluster_centers: clusters centers to initialise, if None then use Xavier uniform
        """
        super(ClusterAssignment, self).__init__()
        self.embedding_dimension = embedding_dimension
        self.cluster_number = cluster_number
        self.alpha = alpha
        if cluster_centers is None:
            initial_cluster_centers = torch.zeros(
                self.cluster_number, self.embedding_dimension, dtype=torch.float
            )
            nn.init.xavier_uniform_(initial_cluster_centers)
        else:
            # Convert NumPy array to PyTorch tensor
            # initial_cluster_centers = torch.tensor(cluster_centers, dtype=torch.float)
            initial_cluster_centers = cluster_centers.clone().detach().to(torch.float)
        self.cluster_centers = Parameter(initial_cluster_centers)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute the soft assignment for a batch of feature vectors, returning a batch of assignments
        for each cluster.

        :param batch: FloatTensor of [batch size, embedding dimension]
        :return: FloatTensor [batch size, number of clusters]
        """
        norm_squared = torch.sum((batch.unsqueeze(1) - self.cluster_centers) ** 2, 2)
        numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
        power = float(self.alpha + 1) / 2
        numerator = numerator ** power
        return numerator / torch.sum(numerator, dim=1, keepdim=True)



class IGAE_encoder(nn.Module):

    def __init__(self, gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, n_input):
        super(IGAE_encoder, self).__init__()
        self.gnn_1 = GCNLayer(n_input, gae_n_enc_1)
        self.gnn_2 = GCNLayer(gae_n_enc_1, gae_n_enc_2)
        self.gnn_3 = GCNLayer(gae_n_enc_2, gae_n_enc_3)
        self.s = nn.Sigmoid()

    def forward(self, x, adj):
        z = self.gnn_1(x, adj, active=True)
        z = self.gnn_2(z, adj, active=True)
        z_igae = self.gnn_3(z, adj, active=False)
        z_igae_adj = self.s(torch.mm(z_igae, z_igae.t()))
        return z_igae, z_igae_adj


class IGAE_decoder(nn.Module):

    def __init__(self, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, n_input):
        super(IGAE_decoder, self).__init__()
        self.gnn_4 = GCNLayer(gae_n_dec_1, gae_n_dec_2)
        self.gnn_5 = GCNLayer(gae_n_dec_2, gae_n_dec_3)
        self.gnn_6 = GCNLayer(gae_n_dec_3, n_input)
        self.s = nn.Sigmoid()

    def forward(self, z_igae, adj):
        z = self.gnn_4(z_igae, adj, active=True)
        z = self.gnn_5(z, adj, active=True)
        z_hat = self.gnn_6(z, adj, active=True)
        z_hat_adj = self.s(torch.mm(z_hat, z_hat.t()))
        return z_hat, z_hat_adj


class SelfExpression(nn.Module):
    
    def __init__(self, n):
        super(SelfExpression, self).__init__()
        self.Coefficient = Parameter(1.0e-5 * torch.ones(n, n, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        y = torch.matmul(self.Coefficient, x)
        return y



# https://ojs.aaai.org/index.php/AAAI/article/view/17198
# https://github.com/WxTu/DFCN/blob/master/IGAE.py
class GCNLayer(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super(GCNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act = nn.Tanh()
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=False):
        support = torch.mm(features, self.weight)
        output = torch.spmm(adj, support)
        if active:
            output = self.act(output)
        return output
    
    def __str__(self) -> str:
        return f"GCNLayer(in_features={self.in_features}, out_features={self.out_features})"
    
    def __repr__(self):
        return self.__str__()
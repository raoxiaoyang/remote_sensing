import numpy as np
import torch
from torch.optim import Adam
import torch.nn as nn
import torch.nn.functional as F
from Preprocess import load_label
from utils import process_adj, setup_seed, my_clustering_gpu, read_mat, random_sample_pixel_from_sp
from models import DualIGAE, KMeans, ClusterAssignment
from utils import spectral_clustering, err_rate, full_metric, visualization, setup_seed, sinkhorn_torch
import pandas as pd
import warnings
import os
import sys
import argparse
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt


# config
run_dir=os.path.dirname(sys.argv[0])
if run_dir=='':
    run_dir='.'
os.chdir(run_dir)

device = torch.device('cuda:0')

parser = argparse.ArgumentParser(description="VAE-based 3D-CNN train")
parser.add_argument('--dataset', type=str)
parser.add_argument('--pretrain_epochs', type=int)
parser.add_argument('--train_epochs', type=int)
parser.add_argument('--lr', type=float)
parser.add_argument('--n_sp', type=int)
parser.add_argument('--n_classes', type=int)
parser.add_argument('--weight_coef', type=float)
parser.add_argument('--weight_selfExp', type=float)
parser.add_argument('--weight_con', type=float)
parser.add_argument('--lambda1', type=float)
parser.add_argument('--lambda2', type=float)
parser.add_argument('--neg', type=float)
parser.add_argument('--lambda4', type=float)
parser.add_argument('--k', type=int)
parser.add_argument('--theta', type=float)
parser.add_argument('--alpha', type=float)
parser.add_argument('--dim_subspace', type=int)
parser.add_argument('--ro', type=float)
parser.add_argument('--height', type=int)
parser.add_argument('--width', type=int)

args = parser.parse_args()

gae_n_enc_1 = gae_n_dec_3 = 128
gae_n_enc_2 = gae_n_dec_2 = 256
gae_n_enc_3 = gae_n_dec_1 = 512
proj_n = 512

args.opt_parameter = 5

pretrain_epochs = args.pretrain_epochs
train_epochs = args.train_epochs
lr = args.lr
n_sp = args.n_sp
n_classes = args.n_classes

weight_coef = args.weight_coef
weight_selfExp = args.weight_selfExp
weight_con = args.weight_con
lambda1 = args.lambda1
lambda2 = args.lambda2
neg = args.neg
lambda4 = args.lambda4
k = args.k
theta = args.theta

alpha = args.alpha  # threshold of C
dim_subspace = args.dim_subspace  # dimension of each subspace
ro = args.ro  #

height = args.height
width = args.width


# experiment
cnn_encoding = np.load(f'pretrained_emb/{args.dataset}_pretrained_emb.npy')

label, label_gt, labeled_p_in_sp = load_label(args.dataset, n_sp=n_sp)

sp_map = read_mat(f'sp_seg_map/{args.dataset}_sp_map_{n_sp}.mat').astype(np.int32)
sp_map = sp_map.reshape(-1)

p_in_sp_list=[]
for i in range(n_sp):
    ids=np.where(sp_map==i)[0]
    p_in_sp_list.append(ids)

N = cnn_encoding.shape[0]
pixel_in_sp = np.zeros((N, n_sp), dtype=np.float32) 
for i in range(N):
    pixel_in_sp[i, sp_map[i]] = 1
sp_feat_np = np.matmul(pixel_in_sp.T, cnn_encoding) 
sp_feat = torch.from_numpy(sp_feat_np).to(device)
feat_dim = sp_feat_np.shape[1]

adj = np.load(f'sp_adj/{args.dataset}_sp_adj_{n_sp}.npy')
adj = process_adj(adj) 
adj = adj.to(device)

csv_path = f'kmeans_ablation_csv/{args.dataset}'
if not os.path.exists(csv_path):
    os.makedirs(csv_path)

for seed in range(1001,1011):
    setup_seed(seed)
    print('seed:', seed)
        
   

    # train
    model = DualIGAE(gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, proj_n, feat_dim, n_sp, n_classes, device)
    
    optimizer = Adam(model.parameters(), lr=lr)

    best_oa = 0
    best_aa = 0
    best_kappa = 0
    best_nmi = 0
    best_ari = 0
    best_f1=0
    best_precision=0
    best_recall=0
    best_purity = 0
    best_metric = 0

    show = 50
    accw_max = 0

    for epoch in range(train_epochs):
        model.train()
        optimizer.zero_grad()

     
        z1_embs, z1_embs_recon, x1_recon, adj1, z2_embs, z2_embs_recon, x2_recon, adj2, Z = model(
            sp_feat, adj
        )
        Z_copy = Z.detach()
        if epoch == 0:
            kmeans = KMeans(Z_copy, n_clusters=n_classes, device=device)
            centers, predict_labels = kmeans.center, kmeans.predict_labels
            model.update_cluster_center(centers)

        class_assign_model = ClusterAssignment(n_classes, len(Z.T), 1, model.centers)
        temp_class = class_assign_model(Z)

        if epoch // 10 == 0:
            p_distribution = torch.tensor(sinkhorn_torch(temp_class, args.opt_parameter, torch.ones(Z.shape[0]).to(device), torch.bincount(predict_labels, minlength=n_classes).float().to(device))).float().to(device).detach()
            q_max, q_max_index = torch.max(p_distribution, dim=1)
        KL_loss_function = nn.KLDivLoss(reduction='sum')
        loss_cluster = KL_loss_function(temp_class, p_distribution) / temp_class.shape[0]

        loss_dsc, loss_neg = model.loss_fn(
            sp_feat, z1_embs, z1_embs_recon, x1_recon, z2_embs, z2_embs_recon, x2_recon,
            weight_coef, weight_selfExp, weight_con, lambda1, lambda2, neg, lambda4, k ,theta
        )
        loss =  loss_cluster + loss_dsc + loss_neg
        print('Epoch %02d: loss=%.4f, loss_dsc=%.4f, loss_cluster=%.4f, loss_neg=%.4f' %
            (epoch, loss.item(), loss_dsc.item(), loss_cluster.item(), loss_neg.item()))
        
        loss.backward()
        optimizer.step()

        if epoch % show == 0 or epoch == train_epochs - 1:
            kmeans_for_res = KMeans(Z_copy, n_classes, device)
            y_predw = kmeans_for_res.predict_labels.detach().cpu().numpy()
            pixel_predw = y_predw[labeled_p_in_sp]

            # C_w1 = model.self_expression1.Coefficient.detach().to('cpu').numpy()
            # C_w2 = model.self_expression2.Coefficient.detach().to('cpu').numpy()
            # C_w = (C_w1 + C_w2) / 2
            # y_predw = spectral_clustering(C_w, n_classes, dim_subspace, alpha, ro)
            # pixel_predw = y_predw[labeled_p_in_sp]
            
            '''acc (gress)'''
            # err_t, nmi_t, purity_t = err_rate(label_gt, pixel_predw)
            # acc_t = 1 - err_t

            # if acc_t > accw_max:
            #     state_dict = {
            #         'encoder1': model.encoder1.state_dict(),
            #         'enocder2': model.encoder2.state_dict(),
            #         'self_expression1': model.self_expression1.state_dict(),
            #         'self_expression2': model.self_expression2.state_dict(),
            #         'projector1': model.projector1.state_dict(),
            #         'projector2': model.projector2.state_dict(),
            #     }
            #     accw_max = acc_t
            #     nmiw_max = nmi_t
            # print("subspace clustering acc: %.4f" % acc_t)

            oa, aa, kappa, nmi, ari, f1, precision, recall, purity = full_metric(label_gt, pixel_predw)
            metric=kappa + nmi + ari
            if metric >= best_metric:
                best_oa = oa
                best_aa = aa
                best_kappa = kappa
                best_nmi = nmi
                best_ari = ari
                best_f1=f1
                best_precision=precision
                best_recall=recall
                best_purity = purity
                best_metric = metric

                bg_true = np.zeros(height * width)
                bg_pred = np.zeros(height * width)
                label_ids = np.where(label>=0)[0]
                label_gt = label_gt + 1
                pixel_predw = pixel_predw + 1
                bg_true[label_ids] = label_gt
                bg_pred[label_ids] = pixel_predw
                bg_true = bg_true.reshape((height, width))
                bg_pred = bg_pred.reshape((height, width))

                # colors = ['black',  # 背景
                #         '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF', '#FFA500', '#800080',
                #         '#00FF7F', '#FF4500', '#2E8B57', '#DAA520', '#9ACD32', '#20B2AA', '#FA8072', '#8B4513',
                #         '#FFFFFF']  # 示例中的最后一个颜色用于第16类
                # cmap = ListedColormap(colors)
                # norm = plt.Normalize(0, len(colors) - 1)
                # img_true = cmap(norm(bg_true))
                # img_pred = cmap(norm(bg_pred))
                # plt.figure(1)
                # plt.imshow(img_true)
                # plt.axis('off')
                # plt.savefig(f"{args.dataset}_true.png")
                # plt.close(1)

                # plt.figure(2)
                # plt.imshow(img_pred)
                # plt.axis('off')
                # plt.savefig(f"{args.dataset}_pred_{seed}.png")
                # plt.close(2)

            print(f'epoch:{epoch}, oa:{oa}, aa:{aa}, kappa:{kappa}, nmi:{nmi}, ari:{ari}, f1:{f1}, precision:{precision}, recall:{recall}, purity:{purity}, best oa:{best_oa}, best_aa:{best_aa}, best kappa:{best_kappa}, best nmi:{best_nmi}, best_ari:{best_ari}, best_f1:{best_f1}, best_precision:{best_precision}, best_recall:{best_recall}, best_purity:{best_purity}')
    


    print(f'best oa:{best_oa}')
    print(f'best aa:{best_aa}')
    print(f'best kappa:{best_kappa}')
    print(f'best nmi:{best_nmi}')
    print(f'best ari:{best_ari}')
    print(f'best f1:{best_f1}')
    print(f'best precision:{best_precision}')
    print(f'best recall:{best_recall}')
    print(f'best purity:{best_purity}')
    dic={
        'oa':[best_oa],
        'aa':[best_aa],
        'kappa':[best_kappa],
        'nmi':[best_nmi],
        'ari':[best_ari],
        'f1':[best_f1],
        'precision':[best_precision],
        'recall':[best_recall],
        'purity':[best_purity],
    }
    df=pd.DataFrame(dic)

    filename=f'kmeans_ablation_csv/{args.dataset}/{args.n_sp}_{args.weight_coef}_{args.weight_selfExp}_{args.weight_con}_{args.dataset}_res.csv'

    if not os.path.exists(filename):
        df.to_csv(filename, index=False, header=True, encoding='utf-8')
    else:
        df.to_csv(filename, mode='a', index=False, header=False, encoding='utf-8')

filename=f'kmeans_ablation_csv/{args.dataset}/{args.n_sp}_{args.weight_coef}_{args.weight_selfExp}_{args.weight_con}_{args.dataset}_res.csv'
df=pd.read_csv(filename)
mean_values = df.mean()
var_values = df.var()
mean_row = pd.DataFrame(mean_values).T  # .T 转置为行
var_row = pd.DataFrame(var_values).T
var_row.to_csv(filename, mode='a', index=False, header=False, encoding='utf-8')
mean_row.to_csv(filename, mode='a', index=False, header=False, encoding='utf-8')
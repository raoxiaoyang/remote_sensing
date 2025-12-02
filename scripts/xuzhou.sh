run_dir=~/tmp/RS
python_rs=~/miniconda3/envs/torch/bin/python

cd $run_dir || { echo "can't enter workspace $RUN_DIR"; exit 1; }



# $python_rs train_10_ablation.py \
#     --dataset xuzhou \
#     --pretrain_epochs 100 \
#     --train_epochs 600 \
#     --lr 0.00001 \
#     --n_sp 2627 \
#     --n_classes 9 \
#     --weight_coef 1 \
#     --weight_selfExp 10 \
#     --weight_con 10 \
#     --lambda1 1e-2 \
#     --lambda2 1e-4 \
#     --neg 1e-2 \
#     --lambda4 1e-2 \
#     --k 14 \
#     --theta 0.6 \
#     --alpha 0.12 \
#     --dim_subspace 4 \
#     --ro 5 \
#     --height 500 \
#     --width 260



$python_rs train_10.py \
    --dataset xuzhou \
    --pretrain_epochs 100 \
    --train_epochs 600 \
    --lr 0.00001 \
    --n_sp 2627 \
    --n_classes 9 \
    --weight_coef 1 \
    --weight_selfExp 10 \
    --weight_con 10 \
    --lambda1 1e-2 \
    --lambda2 1e-4 \
    --neg 1e-4 \
    --lambda4 1e-4 \
    --k 14 \
    --theta 0.6 \
    --alpha 0.75 \
    --dim_subspace 4 \
    --ro 4 \
    --height 500 \
    --width 260


# ro = 1,2
# dim_subspace = 4,6
# alpha = 0.75, 0.85
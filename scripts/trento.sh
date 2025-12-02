run_dir=~/tmp/RS
python_rs=~/miniconda3/envs/torch/bin/python

cd $run_dir || { echo "can't enter workspace $RUN_DIR"; exit 1; }



# $python_rs train_10_ablation.py \
#     --dataset Trento \
#     --pretrain_epochs 100 \
#     --train_epochs 500 \
#     --lr 0.00001 \
#     --n_sp 2064 \
#     --n_classes 6 \
#     --weight_coef 10 \
#     --weight_selfExp 10 \
#     --weight_con 0.1 \
#     --lambda1 1e-2 \
#     --lambda2 1e-4 \
#     --neg 1e-4 \
#     --lambda4 1e-2 \
#     --k 14 \
#     --theta 0.6 \
#     --alpha 0.12 \
#     --dim_subspace 4 \
#     --ro 5 \
#     --height 166 \
#     --width 600


$python_rs train_10_ablation_without_clu.py \
    --dataset Trento \
    --pretrain_epochs 100 \
    --train_epochs 500 \
    --lr 0.00001 \
    --n_sp 2064 \
    --n_classes 6 \
    --weight_coef 10 \
    --weight_selfExp 10 \
    --weight_con 0.1 \
    --lambda1 1e-2 \
    --lambda2 1e-4 \
    --neg 1e-4 \
    --lambda4 1e-2 \
    --k 14 \
    --theta 0.6 \
    --alpha 0.12 \
    --dim_subspace 4 \
    --ro 5 \
    --height 166 \
    --width 600

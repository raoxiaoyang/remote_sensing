run_dir=~/tmp/RS
python_rs=~/miniconda3/envs/torch/bin/python

cd $run_dir || { echo "can't enter workspace $RUN_DIR"; exit 1; }


# for n_sp in 3192 ;do
#     for weight_coef in 1 10; do  
#         for weight_selfExp in 0.1 1 10; do
#             for weight_con in 0.1 1 10; do
#             $python_rs train_10.py \
#                 --dataset PU \
#                 --pretrain_epochs 100 \
#                 --train_epochs 600 \
#                 --lr 0.00001 \
#                 --n_sp $n_sp \
#                 --n_classes 9 \
#                 --weight_coef $weight_coef \
#                 --weight_selfExp $weight_selfExp \
#                 --weight_con $weight_con \
#                 --lambda1 0.001 \
#                 --lambda2 0.001 \
#                 --neg 0.001 \
#                 --lambda4 0.001 \
#                 --k 14 \
#                 --theta 0.6 \
#                 --alpha 0.12 \
#                 --dim_subspace 4 \
#                 --ro 5 \
#                 --height 610 \
#                 --width 340
#             done
#         done
#     done
# done

$python_rs train_10.py \
    --dataset PU \
    --pretrain_epochs 100 \
    --train_epochs 1000 \
    --lr 0.00001 \
    --n_sp 2584 \
    --n_classes 9 \
    --weight_coef 1 \
    --weight_selfExp 10 \
    --weight_con 0.1 \
    --lambda1 1e-2 \
    --lambda2 1e-2 \
    --neg 1e-3 \
    --lambda4 1e-4 \
    --k 20 \
    --theta 0.7 \
    --alpha 0.85 \
    --dim_subspace 5 \
    --ro 1 \
    --height 610 \
    --width 340
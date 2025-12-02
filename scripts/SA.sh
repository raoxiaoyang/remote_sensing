run_dir=.
python_rs=~/miniconda3/envs/torch/bin/python

cd $run_dir || { echo "can't enter workspace $RUN_DIR"; exit 1; }





$python_rs train_10.py \
    --dataset SA \
    --pretrain_epochs 100 \
    --train_epochs 1000 \
    --lr 0.00001 \
    --n_sp 3060 \
    --n_classes 16 \
    --weight_coef 10 \
    --weight_selfExp 0.1 \
    --weight_con 10 \
    --lambda1 0.001 \
    --lambda2 0.001 \
    --neg 0.001 \
    --lambda4 0.001 \
    --k 14 \
    --theta 0.6 \
    --alpha 0.85 \
    --dim_subspace 5 \
    --ro 4 \
    --height 512 \
    --width 217

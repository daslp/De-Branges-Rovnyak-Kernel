# AHRad N=100, M=20, exponential * 0.5
python train.py \
  --shot 5 \
  --query 15 \
  --way 20 \
  --validation_way 5 \
  --lr 0.0005 \
  --step_size 60 \
  --gamma 0.8 \
  --temperature 10 \
  --dataset MiniImageNet \
  --save_path None \
  --c 0.01 \
  --dim 1024 \
  --init_weights None \
  --gpu 1 \
  --lr_decay True \
  --withkernel True \
  --kernel 0

# AHL N=100, project
python train.py \
  --shot 5 \
  --query 15 \
  --way 20 \
  --validation_way 5 \
  --lr 0.0005 \
  --step_size 60 \
  --gamma 0.8 \
  --temperature 10 \
  --dataset MiniImageNet \
  --save_path None \
  --c 0.01 \
  --dim 1024 \
  --init_weights None \
  --gpu 1 \
  --lr_decay True \
  --withkernel True \
  --kernel 1

# AHPoly N=100, project, b=0., d=1.1
python train.py \
  --shot 5 \
  --query 15 \
  --way 20 \
  --validation_way 5 \
  --lr 0.0005 \
  --step_size 60 \
  --gamma 0.8 \
  --temperature 10 \
  --dataset MiniImageNet \
  --save_path None \
  --c 0.01 \
  --dim 1024 \
  --init_weights None \
  --gpu 1 \
  --lr_decay True \
  --withkernel True \
  --kernel 2

# AHRBF N=100, project, tau=1
python train.py \
  --shot 5 \
  --query 15 \
  --way 20 \
  --validation_way 5 \
  --lr 0.0005 \
  --step_size 60 \
  --gamma 0.8 \
  --temperature 10 \
  --dataset MiniImageNet \
  --save_path None \
  --c 0.01 \
  --dim 1024 \
  --init_weights None \
  --gpu 1 \
  --lr_decay True \
  --withkernel True \
  --kernel 3

# AHLap N=100, project, tau=0.05
python train.py \
  --shot 5 \
  --query 15 \
  --way 20 \
  --validation_way 5 \
  --lr 0.0005 \
  --step_size 60 \
  --gamma 0.8 \
  --temperature 10 \
  --dataset MiniImageNet \
  --save_path None \
  --c 0.01 \
  --dim 1024 \
  --init_weights None \
  --gpu 1 \
  --lr_decay True \
  --withkernel True \
  --kernel 4
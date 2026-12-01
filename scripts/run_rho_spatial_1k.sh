#!/usr/bin/env bash
set -euo pipefail

cd /mnt/Data/RIght/LoGeR
python=/home/pi/miniconda3/envs/loger/bin/python
base=runs/cross3r_dense_joint_se3_from5k/latest.pt
rho_dir=runs/satellite_rho_spatial/rho_only
spatial_dir=runs/satellite_rho_spatial/spatial_d36
joint_dir=runs/satellite_rho_spatial/joint_rho_spatial

while [[ ! -f "$rho_dir/summary.json" ]]; do
    sleep 20
done

"$python" -u -m train.train_alternating_satellite \
    --config configs/spatial_d36_1k.yaml \
    --init-checkpoint "$base" 2>&1 | tee /tmp/loger_spatial_d36_1k.log

"$python" -u -m train.train_alternating_satellite \
    --config configs/joint_rho_spatial_1k.yaml \
    --init-checkpoint "$spatial_dir/best.pt" \
    --rho-checkpoint "$rho_dir/latest.pt" 2>&1 | tee /tmp/loger_joint_rho_spatial_1k.log

#!/usr/bin/env bash
set -euo pipefail

cd /mnt/Data/RIght/LoGeR
python=/home/pi/miniconda3/envs/loger/bin/python
root=runs/satellite_rho_spatial
sequence=/mnt/Data/RIght/MovingDrone_Tiles/rural1/tile01

while [[ ! -f "$root/joint_rho_spatial/summary.json" ]]; do
    sleep 20
done

for stage in rho_only spatial_d36 joint_rho_spatial; do
    for frames in 120; do
        checkpoint="$root/$stage/best.pt"
        if [[ "$stage" == "rho_only" ]]; then
            checkpoint="$root/$stage/latest.pt"
        fi
        "$python" -u -m scripts.evaluate_satellite_ablation \
            --checkpoint "$checkpoint" \
            --config "configs/${stage}_1k.yaml" \
            --sequence "$sequence" --num-frames "$frames" \
            --point-stride 16 --output "$root/$stage/ablation_${frames}_rural1" \
            --device cuda:0
    done
done

for frames in 24 256 512; do
    "$python" -u -m scripts.evaluate_satellite_ablation \
        --checkpoint "$root/joint_rho_spatial/best.pt" \
        --config configs/joint_rho_spatial_1k.yaml \
        --sequence "$sequence" --num-frames "$frames" \
        --point-stride 16 --output "$root/joint_rho_spatial/ablation_${frames}_rural1" \
        --device cuda:0
done

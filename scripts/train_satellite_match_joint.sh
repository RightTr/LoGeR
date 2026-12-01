#!/usr/bin/env bash
set -euo pipefail

cd /mnt/Data/RIght/LoGeR
python=/home/pi/miniconda3/envs/loger/bin/python
warmup=runs/satellite_match_original_2k
joint=runs/satellite_match_joint_5k
control=runs/satellite_match_control_5k

mkdir -p "$warmup" "$joint" "$control"

"$python" -u -m train.train_alternating_satellite \
    --config configs/satellite_match_original_2k.yaml \
    2>&1 | tee -a "$warmup/train.log"

"$python" - "$warmup" <<'PY'
import json
import sys
from pathlib import Path
import torch

run = Path(sys.argv[1])
best = torch.load(run / "best.pt", map_location="cpu", mmap=True,
                  weights_only=False)
step = best["step"]
metrics = json.loads((run / "val_monnitor" /
                      f"validation_step_{step:04d}.json").read_text())["by_condition"]
correct = metrics["correct"]
wrong = metrics["wrong"]
shuffled = metrics["shuffled"]
recall = correct["match_recall_10m"]
if not (recall >= 0.2
        and recall >= wrong["match_recall_10m"] + 0.05
        and recall >= shuffled["match_recall_10m"] + 0.05
        and correct["match_epe_m"] < correct["position_only_epe_m"]):
    raise SystemExit(f"Stage 1 matching gate failed at step {step}: {metrics}")
print(f"Stage 1 matching gate passed at step {step}: Recall@10m={recall:.3f}")
PY

"$python" -u -m train.train_alternating_satellite \
    --config configs/satellite_match_joint_5k.yaml \
    --init-checkpoint "$warmup/best.pt" \
    2>&1 | tee -a "$joint/train.log"

if [[ "${RUN_CONTROL:-1}" == 1 ]]; then
    "$python" -u -m train.train_alternating_satellite \
        --config configs/satellite_match_control_5k.yaml \
        --init-checkpoint "$warmup/best.pt" \
        2>&1 | tee -a "$control/train.log"
fi

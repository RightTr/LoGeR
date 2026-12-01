# Probabilistic Matching and Registration

## Pipeline

- `layers/spm.py` reads D10 UAV patches and the D10 satellite tokens. Each query produces `S+1` logits; the last class is no-match.
- `train/sat_match.py` creates GT East/North query positions from GT depth and absolute camera pose for **Matching supervision only**. Its Gaussian target uses physical DOP patch centers and a metre-valued sigma. Invalid depth is ignored; a valid point inside the full DOP but outside the fixed crop is a no-match target.
- `train/sat_register.py` projects **predicted** raw UAV points and cameras with predicted satellite pose/rho, then scores the complete detached matching distribution via `logsumexp`. There is no GeoGT regression loss.
- Stage 1 trains only `satellite_matching_head.*`. Stage 2 trains only `satellite_geometry_head.pose_head.*` and `.scale_head.*`; registration explicitly detaches UAV geometry and the matching logits. The projection exposes only satellite yaw and XY translation gradients, retaining the original pose in its forward value.
- The original training mode is unchanged when `matching_enabled` is absent or false. Both new modes use one 6-frame window and disable recurrent rho.

## Coordinate conventions checked

- Satellite encoder and orthographic head both use 14-pixel patches. The first patch center is crop pixel `(7, 7)`.
- DOP East increases rightward; North increases upward. GSD is `(xmax-xmin)/(W-1)` and `(ymax-ymin)/(H-1)`.
- `rho` is LoGeR model units per original DOP pixel. Registration applies no extra factor of 14 or GSD before converting crop pixels to East/North.
- `satellite_geometry.pose` is relative to the first camera. Projection uses `inverse(T_sat) @ inverse(T_cam0) @ T_cami`.
- [Stage-0 GT overlay](runs/satellite_match_stage0/gt_queries.png) shows 51 in-crop points among 64 sampled queries for the first Berliner Dom validation window. These points visually land on plausible roofs, roads, and trees.

## Checks run without training

- CPU synthetic tests: 5 passed, covering soft labels, no-match, patch centers, North direction, predicted projection, multimodal registration, skip behavior, and gradient separation.
- Actual 5k Normal checkpoint loaded with only the 13 new matching tensors missing. Stage 1 had 13 trainable matching tensors and no other trainable parameters.
- Original LoGeR* checkpoint also loaded through the unchanged strict compatibility path; the new mode still exposed only the 13 Matching Head tensors for training.
- Actual 6-frame forward: logits `(1, 96, 5477)`, matching loss `8.7542`, valid GT query fraction `0.8333`; Matching Head had gradients and all base parameters had none.
- Actual 6-frame Stage 2 backward with reliability thresholds relaxed for this smoke test: registration loss `28.1222`, no skipped query; satellite pose/rho branches had gradients and all base/Matching parameters had none. No optimizer step was performed.

## Remaining experimental checks

- Matching quality and confidence calibration require Stage 1 training. The validation code records Correct/Wrong/Shuffled results, Recall@5m/10m, EPE, no-match rate, valid fraction, and the position-only baseline. No trained Matching checkpoint exists yet, so these comparisons have no meaningful performance conclusion.
- GT depth continuity is filtered locally; wall visibility and repeated-pattern ambiguity are not fully resolved by this heuristic. Review additional GT overlays before treating every query as reliable.
- Stage 2 defaults to skip a chunk with fewer than eight reliable queries or insufficient 2D spread. A low loss with a high skip rate is not evidence of registration success.

## Original LoGeR* training script prepared

- [scripts/train_satellite_match_joint.sh](scripts/train_satellite_match_joint.sh) runs 2,000 Matching warmup steps from original LoGeR*, checks held-out Correct versus Wrong/Shuffled Matching, then runs 5,000 joint steps from Stage 1 `best.pt`. It also runs a 5,000-step satellite-only control by default; set `RUN_CONTROL=0` to omit that control.
- Stage 1 trains Matching Head at `1e-4` and alternating satellite attention at `2e-5`. Existing LoGeR and satellite geometry modules are frozen.
- Joint training freezes the UAV and satellite encoders, trains remaining model parameters, and keeps the original UAV local/pose/global/normal and satellite geometry losses active. The independent satellite pose GT loss is weighted zero. Registration stays detached from UAV raw geometry and Matching logits; its weight ramps up across the first 500 joint steps.
- Read-only 6-frame Stage 1 backward from original LoGeR*: 13 Matching tensors and 95 alternating-attention tensors had gradients; all base parameters had none. GPU peak was 7.36 GiB.
- Read-only 6-frame joint backward with registration reliability thresholds relaxed for the smoke test: `total=10.3693`, `uav_normal=0.1862`, `l_match=8.7454`, `l_register=7.3456`. Decoder, point, and camera heads had gradients; UAV Encoder had none. GPU peak was 9.75 GiB. No optimizer step or training run was started.
- `python -m pytest -q train/test_sat_match_pipeline.py`: 3 CPU tests passed after the training script changes. `bash -n scripts/train_satellite_match_joint.sh` and Python compilation also passed.

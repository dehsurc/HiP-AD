#!/usr/bin/env bash
# Power-module pipeline: train PM_det -> extract shared encoder -> PM_map + PM_motion.
# Each stage depends on artifacts from earlier stages; set -e aborts on any failure.
set -eu

export CUDA_VISIBLE_DEVICES=0,1

# 1. Train PM_det from ImageNet-pretrained ResNet50.
# bash tools/dist_train.sh projects/configs/experiments/PM_det_12ep_1_3_seed0.py 2

# 2. Extract shared encoder (img_backbone + img_neck + depth_branch) from PM_det.
#    PM_map's attention groups have a different shape from PM_det, so loading
#    the full PM_det checkpoint produces ~44 silent size-mismatch warnings.
#    Extracting only the shape-compatible encoder keys keeps the next load clean.
# python3 tools/extract_shared_encoder.py \
#     --src work_dirs/exp/PM_det_12ep_1_3_seed0/latest.pth \
#     --out work_dirs/exp/PM_shared_encoder.pth

# 3. Train PM_map on top of the frozen shared encoder.
# bash tools/dist_train.sh projects/configs/experiments/PM_map_12ep_1_3_seed0.py 2

# 4. Train PM_motion on top of the frozen shared encoder + frozen det_* from PM_det.
#    PM_motion's attention shape matches PM_det's, so it loads the full PM_det
#    checkpoint directly (no extraction needed).
bash tools/dist_train.sh projects/configs/experiments/PM_motion_12ep_1_3_seed0.py 2

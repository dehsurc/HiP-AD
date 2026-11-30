#!/usr/bin/env bash
# Auto-launch stage2@64 (E15) once stage1@64 (E14) finishes and frees the GPUs.
# Watches for the stage1 final checkpoint AND the stage1 train process exit,
# then starts stage2 DDP on GPU0,2.
set -u
cd /home/yongjae/e2e/HiP-AD-revision
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hipad

S1_CKPT=work_dirs/exp/E14_stage1_12ep_dim64/iter_21096.pth
S2_CFG=projects/configs/experiments/E15_stage2_18ep_dim64.py
S2_LOG=work_dirs/exp/E15_stage2_18ep_dim64/launch.log
mkdir -p work_dirs/exp/E15_stage2_18ep_dim64

echo "[chain] $(date) waiting for stage1 final ckpt: $S1_CKPT"
while true; do
  if [ -f "$S1_CKPT" ] && ! pgrep -f "tools/train.py.*E14_stage1_12ep_dim64" >/dev/null 2>&1; then
    echo "[chain] $(date) stage1 complete detected"
    break
  fi
  sleep 120
done

# settle: ensure stage1 GPU memory fully released
sleep 30
echo "[chain] $(date) launching stage2@64 on GPU0,2"
CUDA_VISIBLE_DEVICES=1,2 PORT=29688 bash tools/dist_train.sh "$S2_CFG" 2 2>&1 | tee "$S2_LOG"
echo "[chain] $(date) stage2 launch process ended"

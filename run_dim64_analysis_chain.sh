#!/usr/bin/env bash
# Auto-run the full gradient analysis on stage2@64 epochs 1/9/18 once stage2
# (E15) finishes. Runs on GPU2 per request. Validated end-to-end via the
# epoch-1 smoke test (M2 conflict) before this chain was created.
set -u
cd /home/yongjae/e2e/HiP-AD-revision
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hipad

S2_CKPT=work_dirs/exp/E15_stage2_18ep_dim64/iter_31644.pth
LOG=gradient_analysis_results/full_analysis.log
mkdir -p gradient_analysis_results

echo "[analysis-chain] $(date) waiting for stage2 final ckpt: $S2_CKPT"
while true; do
  if [ -f "$S2_CKPT" ] && ! pgrep -f "tools/train.py.*E15_stage2_18ep_dim64" >/dev/null 2>&1; then
    echo "[analysis-chain] $(date) stage2 complete detected"
    break
  fi
  sleep 120
done

# settle: let stage2 GPU memory release
sleep 30
echo "[analysis-chain] $(date) running gradient analysis on 1ep,9ep,18ep (GPU2)"
CUDA_VISIBLE_DEVICES=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. python tools/run_gradient_analysis.py \
    --config configs/gradient_analysis_dim64.yaml \
    --checkpoints 1ep,9ep,18ep \
    --modules M2,M5,M6,M7 \
    --no-supplementary \
    2>&1 | tee "$LOG"
echo "[analysis-chain] $(date) analysis finished"

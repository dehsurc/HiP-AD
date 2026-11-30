#!/bin/bash
# GPU 학습 완료 대기 후 전체 체크포인트 순차 평가 스크립트
# Usage: nohup bash wait_and_eval.sh &

TRAIN_PID=3340137
CHECK_INTERVAL=60
CKPT_DIR="/home/yongjae/e2e/HiP-AD/data_nusc/nuscenes/yong/hipad_nusc_pcgrad"
CONFIG="projects/configs/hipad_nusc_stage2_pcgrad.py"
LOG_FILE="/home/yongjae/e2e/HiP-AD/eval_monitor.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log "=== 모니터링 시작 ==="
log "대기 중인 학습 PID: $TRAIN_PID"

while kill -0 "$TRAIN_PID" 2>/dev/null; do
    log "학습 진행 중 (PID $TRAIN_PID 생존 확인)"
    sleep "$CHECK_INTERVAL"
done

log "학습 프로세스 종료 감지!"
sleep 10

cd /home/yongjae/e2e/HiP-AD

CKPTS=($(ls "$CKPT_DIR"/iter_*.pth 2>/dev/null | sort -t_ -k2 -n))
log "발견된 체크포인트: ${#CKPTS[@]}개"

for ckpt in "${CKPTS[@]}"; do
    name=$(basename "$ckpt")
    log "========== 평가 시작: $name =========="

    PYTHONPATH=/home/yongjae/e2e/HiP-AD:$PYTHONPATH python tools/test.py \
      "$CONFIG" "$ckpt" --eval bbox 2>&1 | tee -a "$LOG_FILE"

    log "========== 평가 완료: $name (exit: ${PIPESTATUS[0]}) =========="
done

log "=== 전체 평가 완료 ==="

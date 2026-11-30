cd /home/yongjae/e2e/HiP-AD
PY=/home/yongjae/miniconda3/envs/hipad/bin/python
CFG=projects/configs/experiments/E2_E1_stage2_18ep_new.py

# 1) ATTITTUD (3ep base + 2ep 수술 = 5ep 상당)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. $PY tools/test.py $CFG \
  work_dirs/exp/E10_attittud_b1_ft3ep/iter_56260.pth \
  --eval bbox --out eval_attittud_5ep.pkl 2>&1 | tee eval_attittud_5ep.log

# 2) baseline 6ep (ATTITTUD 완주본의 등가 기준)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. $PY tools/test.py $CFG \
  ckpts/rev_nusc/70+stage2_6ep.pth \
  --eval bbox --out eval_base_6ep.pkl 2>&1 | tee eval_base_6ep.log

# 3) baseline 3ep (ATTITTUD 시작점 = 하한)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. $PY tools/test.py $CFG \
  ckpts/rev_nusc/70+stage2_3ep.pth \
  --eval bbox --out eval_base_3ep.pkl 2>&1 | tee eval_base_3ep.log
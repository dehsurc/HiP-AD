CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$(pwd)" python tools/test.py \
  /home/yongjae/e2e/HiP-AD/work_dirs/exp/E1_oracle_det_18ep_1_3_seed0/E1_oracle_det_18ep_1_3_seed0.py \
  /home/yongjae/e2e/HiP-AD/work_dirs/exp/E1_oracle_det_18ep_1_3_seed0/latest.pth \
  --eval bbox \ &&

PYTHONPATH="$(pwd)" python tools/test.py \
  /home/yongjae/e2e/HiP-AD/work_dirs/exp/E1_stage1_12ep_1_3_seed0/E1_stage1_12ep_1_3_seed0.py \
  /home/yongjae/e2e/HiP-AD/work_dirs/exp/E1_stage1_12ep_1_3_seed0/latest.pth \
  --eval bbox
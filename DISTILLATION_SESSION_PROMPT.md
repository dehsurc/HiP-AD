# HiP-AD Distillation 구현 세션 안내 프롬프트

아래 내용을 새 세션 시작 시 붙여넣으세요.

---

## 붙여넣을 프롬프트

```
나는 자율주행 E2E 모델(HiP-AD) 연구를 하고 있어.
BEVFusion(Camera+LiDAR fusion) Teacher → HiP-AD Student로 module별 knowledge distillation을 구현해야 해.

## 현재 완료된 작업

1. **BEVFusion Teacher 캐시 완료**
   - 경로: `/home/yongjae/e2e/HiP-AD/data/teacher_cache/teacher_cache.pkl`
   - 234,769개 전체 train 샘플 캐싱 완료 (2.1GB, float16)
   - 저장 키: heatmap[9,200], center[2,200], height[1,200], dim[3,200], rot[2,200], vel[2,200]
   - 200 proposals per sample, TransFusion decoder raw outputs (dense_heatmap/BEV feature 제외)
   - 캐싱 스크립트: `/home/yongjae/e2e/bevfusion/tools/cache_teacher.py`

2. **Gradient conflict 분석 도구 구현 완료**
   - `/home/yongjae/e2e/HiP-AD/tools/analyze_gradient_conflict.py` (2172줄)
   - 아직 미수정 사항: `--checkpoint` required=True → required=False (--checkpoints 모드 충돌), analyze_checkpoints multi-GPU 미지원

## HiP-AD 구조 요약
- Modular E2E: det, map, motion, plan, ego 5개 task
- Detection head: TransFusion 기반, 200 proposals
- Config: `/home/yongjae/e2e/HiP-AD/projects/configs/hipad_b2d_stage2.py`
  - fp16(loss_scale=32.0), AdamW, gradient clipping(max_norm=25)
  - num_gpus=8, batch_size=6, num_epochs=18
- 모델 코드: `/home/yongjae/e2e/HiP-AD/projects/mmdet3d_plugin/models/sparse_onedecoder.py`
  - loss 결합: lines 1095-1117 (모든 task loss를 dict merge)
- Instance bank: `/home/yongjae/e2e/HiP-AD/projects/mmdet3d_plugin/models/instance_bank.py`
  - feat_grad: det=False, map=True
- Loss weights: loss_det_cls=2.0, loss_map_cls=1.0, loss_plan_cls=0.5, loss_motion_cls=0.2

## Teacher vs Student 출력 형태 비교 (중요!)

| 항목 | BEVFusion Teacher (cache) | HiP-AD Student |
|------|--------------------------|----------------|
| Proposals | **200개** | **900개** |
| Classification | heatmap [9, 200] (9 classes) | classification [B, 900, num_cls] (리스트 x6 decoder layers) |
| Position | center [2, 200] + height [1, 200] | prediction [B, 900, 11] 중 idx 0,1,2 = X,Y,Z |
| Size | dim [3, 200] | prediction idx 3,4,5 = W,L,H (log-scale) |
| Rotation | rot [2, 200] | prediction idx 6,7 = SIN_YAW, COS_YAW |
| Velocity | vel [2, 200] | prediction idx 8,9 = VX, VY |

- Student prediction 11-dim 순서: X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ (box3d.py)
- Teacher cache 텐서는 [C, 200] 형태 (channel-first), Student는 [B, 900, C] 형태
- **Proposal 수 불일치(200 vs 900)** → Hungarian matching 또는 top-K confidence 매칭 필요
- Student det 출력은 6 decoder layer별 리스트 → 마지막 layer 또는 전체 layer distillation 선택 필요
- Quality estimation: Student에 centerness/yawness [B, 900, 2] 있음 (Teacher에는 없음)

## 핵심 코드 위치
- Student det 출력 생성: `models/det/blocks.py` SparseBox3DRefinementModule.forward() (lines 123-156)
- Student decoder loop: `models/sparse_onedecoder.py` SparseOneDecoder.forward() (lines 641-1027)
- Student det loss 계산: `models/det/det_head.py` Sparse4DHead
- Box index 상수: `core/box3d.py` — X,Y,Z,W,L,H,SIN_YAW,COS_YAW,VX,VY,VZ = range(11)
- Config (stage2): `projects/configs/hipad_b2d_stage2.py`

## 현재 HiP-AD에 distillation 코드 없음
- distill 관련 파일/코드 0개 — 새로 구현 필요

## 요청사항
BEVFusion Teacher cache를 활용하여 HiP-AD의 detection module에 knowledge distillation을 적용하는 코드를 구현해줘.

구현해야 할 것:
1. Teacher cache 로딩 및 DataLoader 연동 (token 기반 매칭)
2. Distillation loss 구현 (Teacher의 heatmap/center/height/dim/rot/vel → Student det head 출력 매칭, proposal 수 불일치 해결)
3. 기존 HiP-AD 학습 파이프라인에 distillation loss 통합 (sparse_onedecoder.py loss dict에 추가)
4. Distillation용 config 파일 생성 (hipad_b2d_stage2_distill.py)

참고 논문: Drive-KD (자율주행 E2E knowledge distillation)
BEVFusion 코드: `/home/yongjae/e2e/bevfusion/`
HiP-AD 코드: `/home/yongjae/e2e/HiP-AD/`
```

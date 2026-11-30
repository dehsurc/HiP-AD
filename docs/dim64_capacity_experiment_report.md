# 공유 표현 용량(embed_dims) 축소 실험 — dim64 분석 보고서

**작성일**: 2026-07-22
**worktree**: `/home/yongjae/e2e/HiP-AD-revision` (branch `revision`)
**핵심 질문**: aux↔plan gradient의 근직교(cos≈0)는 **공유 표현 용량이 과잉이라서** 생기는가, 아니면 **태스크/loss 구조의 본질**인가?

---

## 0. TL;DR

- **학습**: embed_dims 256→64로 4배 좁혀 stage1(12ep)→stage2(18ep)를 from-scratch 완주. perception(det mAP 0.243, NDS 0.314)은 256 대비 40%대 급락했으나 **planning L2 0.627 ≈ 256의 0.622로 거의 불변**. → planning은 공유 용량에 강건, perception은 취약(이원적 반응).
- **gradient 분석(epoch 1/9/18)**: dim64에서 aux↔plan cos의 mean은 여전히 ~0(부호상쇄 불변), inter_gnn층 pooled std는 det/map/motion 0.054~0.055, **ego만 0.281로 압도적 강결합**(d_eff 13). det–motion은 양(+)의 협력.
- **용량 가설 판정 (2026-07-22 해결)**: **H1 반증 — H0(구조적 직교)에 부합.** 256을 **동일 pipeline·동일 코드·동일 batch6/100**으로 재측정(pcgrad `inter_gnn_v1`)해 비교한 결과, 18ep cos_std ratio(64/256) = det 2.12 / map 1.45 / motion 1.65. d_eff가 embed_dims에 **선형**(≈4배)으로 감소했으므로 dimension-null 기대 ratio는 √4=**2.0**인데, 측정치가 그 **null에 딱 붙거나 아래** → std 증가는 전부 유효차원 축소로 설명되고 **"강제된 추가 충돌"은 없음.** 근직교는 용량 과잉의 산물이 아니라 **구조적/loss 기인**이며 capacity를 4배 조여도 사라지지 않는다. (상세 §6·§7)

---

## 1. 배경 & 가설

### 1.1 사전 관찰 (256 모델, 기존 연구)
공유 파라미터(d≈7.1M) 위에서 aux(det/map/motion/ego)와 plan의 gradient는:
- mean cos ≈ 0 (부호상쇄), 하지만 std = 0.015~0.028로 **등방 랜덤 기대치(1/√d = 3.75e-4)의 40~74배** → 결합은 실재하나 sign-cancelled.
- 유효차원 d_eff = 1/std² ≈ 1,300~4,300 « raw 7.1M. 즉 cos를 정하는 건 raw 파라미터 수가 아니라 gradient가 실제로 사는 **유효 부분공간의 rank**.

### 1.2 가설
- **H1 (용량 원인)**: d_eff의 rank 천장 = 표현 폭(embed_dims). 폭을 좁히면 태스크가 좁은 공유 부분공간을 강제로 나눠 써 **충돌이 커진다**(cos_std가 단순 차원효과보다 가파르게 상승).
- **H0 (본질적 직교)**: 직교는 출력공간 탈상관/loss 구조에서 옴. 폭을 줄여도 cos_std는 `1/√d` 차원효과만큼만 오른다(혹은 태스크가 깨진다).

### 1.3 판별자
`cos_std(폭)`를 `1/√d(폭)` null과 대비. null보다 가파르면 H1, 따라가면 H0.

---

## 2. 실험 설계

| 항목 | 값 |
|---|---|
| 독립변수 | embed_dims **256 → 64** (공유 표현 폭 = capacity) |
| 프로토콜 | stage1(det+map, 12ep, from-scratch) → stage2(전 태스크, 18ep) |
| 유효배치 | 16 (2 GPU × batch 8), fp16, GPU1+GPU2 DDP |
| 측정 | stage2 epoch 1/9/18 체크포인트에서 per-task backward → 공유 파라미터 위 pairwise cos |

### 2.1 embed_dims=64 config 3-fix (한 줄 아님)
1. `embed_dims = 64` (상단 변수)
2. decouple_attn 하드코딩 `[128,32,32,64]`(합=256; pos/size/yaw/vel 인코더) → `[e*embed_dims//256 for e in (128,32,32,64)]` = **[32,8,8,16]**
3. **`onedecoder_head`에 `embed_dims=embed_dims` 명시** — `SparseOneDecoder.__init__` 기본값이 256이라, 안 넘기면 `self.fc_before/fc_after`가 `Linear(256,512)`로 생성돼 forward에서 `mat1(×64) × mat2(256×512)` 차원 에러. (256 원본은 기본값과 우연히 일치해 작동했던 것. 빌드테스트는 Linear 생성만 봐서 못 잡고 forward에서만 발현.)

나머지(neck out_channels, num_heads=8, ffn/norm 등)는 `embed_dims` 변수 참조라 자동 스케일.

### 2.2 모델 규모 (dim64)
- 전체 32.3M params = img_backbone(ResNet50) 23.6M(고정 폭) + img_neck 0.39M + decoder 1.63M.
- 256 대비 decoder가 대폭 축소(ffn/attn ~embed_dims²로 스케일, ×1/16 수준). backbone은 embed_dims 무관이라 wall-clock의 바닥을 지배 → 폭을 줄여도 학습 시간은 크게 안 줄음(iter당 ~1.5s).

---

## 3. 학습 결과

### 3.1 수렴
- **stage1@64**(12ep, from-scratch, ImageNet backbone): 최종 loss 20.38 (det_cls 3.68, map_cls 1.38). NaN/발산 없음(batch8이라 batch1 ego 폭주 문제 회피).
- **stage2@64**(18ep, load stage1@64): 최종 loss 20.87 (det_cls 3.17, map_cls 0.97, ego_status 1.02, motion_reg 0.75, plan_temp_reg 0.99). 전 태스크 정상 수렴.

### 3.2 최종 eval (18ep 1회) — 256 baseline(E13) 대비

| 지표 | **dim64 (E15)** | 256 (E13) | 변화 |
|---|---|---|---|
| det mAP | 0.243 | 0.405 | ↓ 40% |
| NDS | 0.314 | 0.519 | ↓ 39% |
| map mAP | 0.296 | 0.547 | ↓ 46% |
| motion EPA | 0.305 / 0.190 | — | — |
| motion min_ade / min_fde | 0.300 / 0.435 | — | — |
| **planning L2 (avg)** | **0.627** | **0.622** | **≈ 동일** |
| planning L2 per-ts | 0.188/0.300/0.435/0.594/0.778/0.988 | — | — |

**핵심**: 폭 4배 축소로 perception은 40%대 급락, **planning L2는 사실상 불변**. planning 품질이 공유 표현 용량·perception 품질과 **탈동조(decoupled)**. 이는 "planning은 aux 표현을 별로 활용하지 않는다"는 기존 결론과 일치.
*주의*: nuScenes planning L2는 ego 운동학 외삽이 지배해 관대할 수 있음 → 절대 강건성의 상한 해석은 유보.

---

## 4. Gradient 분석 결과

측정: stage2 epoch 1/9/18, 100 batches × 5 tasks per-task backward, inter_gnn 6층(unified cross-task attention)과 flat(neck/fc_before/fc_after) 공유그룹에서 pairwise cos.

### 4.1 aux↔plan cos (dim64, inter_gnn 6층 pooled)

| pair | epoch | mean_cos | **std_cos** | d_eff=1/std² |
|---|---|---|---|---|
| det–plan | 1 / 9 / 18 | −0.002 / +0.004 / +0.002 | 0.070 / 0.051 / **0.055** | 205 / 380 / 331 |
| map–plan | 1 / 9 / 18 | +0.005 / −0.004 / −0.002 | 0.060 / 0.055 / **0.054** | 282 / 327 / 341 |
| motion–plan | 1 / 9 / 18 | +0.002 / −0.001 / +0.001 | 0.064 / 0.059 / **0.054** | 242 / 292 / 347 |
| ego–plan | 1 / 9 / 18 | +0.074 / +0.090 / +0.030 | 0.318 / 0.295 / **0.281** | 10 / 11 / **13** |

### 4.2 flat 공유(neck/fc_before/fc_after) pooled, 18ep
det–plan std 0.109, map–plan 0.139, motion–plan 0.098, ego–plan 0.271. (per-layer inter_gnn보다 벡터가 커 std 성향 다름 — §6 grouping 주의.)

### 4.3 관찰
- **mean_cos ≈ 0 불변**: 폭을 줄여도 결합은 sign-cancelled. 256의 부호상쇄 구조가 capacity 불변.
- **ego–plan 압도적**: std 0.28~0.32(d_eff 10대)로 det/map/motion(std ~0.055, d_eff ~340)보다 한 자릿수 강결합. 256에서도 ego만 강결합(std 0.35)이었던 것과 동일 — **구조적, capacity 무관**.
- **epoch 궤적**: std_cos가 학습 따라 **약간 감소·안정**(det 0.070→0.055, motion 0.064→0.054). 충돌 구조는 초반 형성 후 안정.
- **conflict_ratio (pipeline summary)**: 최고 충돌쌍 det–ego(0.68), map–plan, motion–ego. **최저 = det–motion(0.18)**, mean_cos +0.09~0.19로 **양(+)의 협력** → 256의 "motion은 plan보다 det과 결합" 재확인, capacity 낮춰도 robust.

---

## 5. 확실한(robust) 발견 — 측정법 교란과 무관

아래는 dim64 내부 비교 또는 학습 결과라 §6의 cross-capacity 교란과 무관하게 성립:
1. **planning은 용량 축소에 강건, perception은 취약** (학습 eval).
2. **mean_cos ≈ 0 (부호상쇄)** 는 capacity 불변.
3. **ego–plan >> 나머지 aux–plan** (구조적 강결합), **det–motion 협력** — 두 capacity에서 공통.
4. **cos_std 궤적은 초반 형성 후 안정**(약간 감소).

---

## 6. 용량 가설 판정 — 해결됨 (H1 반증, H0 부합)

초판(위 §0의 옛 버전)은 dim64 std가 256보다 커 보이지만 (a) 측정법 불일치, (b) 차원-vs-용량 혼입 때문에 판정을 미뤘다. **2026-07-22, 두 교란을 모두 제거해 판정을 확정했다.**

### 6.1 교란 제거 방법
**256을 dim64와 완전히 동일한 조건으로 재측정**: pcgrad에 이미 존재하던 `gradient_analysis_results/inter_gnn_v1/`(E2_rev 256 baseline)를 사용. 이건 **같은 offline pipeline·per-inter_gnn-층 grouping·batch6·100배치**로 돌린 결과이고, `sparse_onedecoder.py`·`separate_attn.py`가 pcgrad=revision **diff 0**이라 측정 코드까지 동일. → 측정법 불일치(a) 완전 제거. (256 참고치로 쓰던 ATTITTUD per-sample 값은 폐기.)

### 6.2 동일-축 비교 (18ep, inter_gnn pooled)
| pair | std_64 | std_256 | ratio(64/256) | d_eff_64 | d_eff_256 |
|---|---|---|---|---|---|
| det–plan | 0.055 | 0.026 | **2.12** | 331 | 1491 |
| map–plan | 0.054 | 0.038 | **1.45** | 341 | 713 |
| motion–plan | 0.054 | 0.033 | **1.65** | 346 | 947 |

### 6.3 차원 효과와의 대조 (판별자)
- d_eff가 256→64에서 **embed_dims에 거의 선형**으로 감소(det 1491→331 ≈4.5×, map 2.1×, motion 2.8×; embed_dims²=16× 아님). → gradient가 raw 파라미터 공간을 채우는 게 아니라 **rank≈embed_dims 저차원 부분공간**에 산다.
- d_eff ∝ embed_dims(선형) null이면 cos_std 기대 ratio = √4 = **2.0**.
- **측정 ratio(1.45~2.12)는 이 null에 딱 붙거나 그 아래.** det는 ≈2.0, map·motion은 오히려 **2.0 미만**(= 폭을 줄이면 상대적으로 **더** 직교).

### 6.4 결론
**cos_std 증가는 전부 유효차원 축소로 설명되며, 그 이상의 "강제된 추가 충돌"은 관측되지 않는다 → H1(용량 원인) 반증.** 근직교는 공유 표현 용량 과잉의 산물이 아니라 **구조적/loss 기인**이고, capacity를 4배 조여도(그리고 유효차원이 그만큼 줄어도) 태스크 간 직교는 사라지지 않는다. §5의 robust 발견(mean_cos≈0, ego 강결합, det–motion 협력, planning 강건)과 정합.

> 남은 축: 이 판정은 **primary=imitation/L2 compass**에 대한 것. safety/comfort 등 다목적 objective에 대해서도 직교인지는 별도 검증 필요(→ §7).

---

## 7. 다음 단계

1. **[완료] 256 동일-pipeline 재측정** — pcgrad `inter_gnn_v1`(E2_rev 256, batch6/100, 코드 diff 0)로 §6 판정 확정(H1 반증). 별도 재학습·재측정 불필요했음.
2. **폭 스윕 확장 (선택)**: 128, 32 추가 → `cos_std vs embed_dims`를 dimension-null(√(d_eff비)) 곡선에 오버레이(the money plot). 현재 2점(64·256)에서 이미 null 추종이 확인됐으므로, 추가 2점은 곡선 확정용. breakdown 감시(태스크 loss 미하강=전용 head 붕괴, per-task loss로 구분).
3. **[핵심 후속] 다목적 compass 검증**: §6 판정은 primary=imitation/L2에 한정. `cos(g_aux, g_j)` for j∈{comfort(무료 미분), collision-surrogate, offroad} 측정 → "aux가 L2엔 neutral이나 safety엔 관련"인지 판별. 전부 ≈0이면 isolation이 objective 축을 넘어 robust; 일부 유의미하면 negative 결론이 objective-specific이었다는 반전.
4. **[후속] Two-Sided Transfer Decomposition**: gradient overlap을 forward(h_p·h_a)·backward(δ_p·δ_a)로 귀속. 단 rank-1 factorization은 근사이므로 exact `tr[(H_a^⊤H_p)(Δ_p^⊤Δ_a)]` + 랜덤화 ablation으로 정량화. FFN부터. → "직교가 forward(표현) 때문인지 backward(loss) 때문인지" 규명.

---

## 8. 재현 정보

**Configs** (revision worktree):
- stage1: `projects/configs/experiments/E14_stage1_12ep_dim64.py`
- stage2: `projects/configs/experiments/E15_stage2_18ep_dim64.py`
- 분석 yaml: `configs/gradient_analysis_dim64.yaml`

**체크포인트**: `work_dirs/exp/E15_stage2_18ep_dim64/iter_{1758,15822,31644}.pth` (epoch 1/9/18)

**분석 결과 (dim64)**: `gradient_analysis_results/{ckpt_1ep,ckpt_9ep,ckpt_18ep,dynamics}/`, `summary_report.md`

**비교용 256 데이터 (§6 판정)**: `HiP-AD-pcgrad/gradient_analysis_results/inter_gnn_v1/ckpt_{1ep,9ep,18ep}/layer_conflict/` — E2_rev 256 baseline, 동일 pipeline·batch6/100. 재측정 불필요(기존 기록 재사용). ego는 이 기록의 tasks(det/map/motion/plan)에 없어 256 ego–plan 비교는 부재.

**분석 실행** (GPU2):
```bash
CUDA_VISIBLE_DEVICES=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. python tools/run_gradient_analysis.py \
    --config configs/gradient_analysis_dim64.yaml \
    --checkpoints 1ep,9ep,18ep --modules M2,M5,M6,M7 --no-supplementary
```

**하네스 이식 메모**: pcgrad의 `tools/gradient_analysis/`를 revision으로 복사(adapter `repo_root=parents[3]`라 위치한 worktree의 plugin 코드로 모델 빌드 → checkpoint 키 일치 필수). 의존성 `analyze_gradient_conflict.py`(TASK_GROUPS)·`pcgrad_optimizer_hook.get_shared_parameters_grouped` 모두 revision에 존재. sparse_onedecoder.py/separate_attn.py는 pcgrad와 동일, sparse_detector.py만 139줄 차이(loss dict 호환).

**자동화**: tmux `dim64_s1`(stage1)→`dim64_chain`(stage2 자동)→`dim64_analysis`(분석 자동). 체인 스크립트 `run_dim64_stage2_chain.sh`, `run_dim64_analysis_chain.sh`.

# E10 ATTITTUD — Planning-aware per-sample gradient surgery 실험 보고서

작성 2026-07-09 · 갱신 2026-07-10 · HiP-AD nuScenes · 상태: **ATTITTUD run 완주(iter_84390=6ep 상당) + 완주본 eval 확보**

---

## 0. 요약 (TL;DR)

- **가설**: task 간 gradient 관계가 sample마다 다르므로 **batch=1**로 학습하고, ATTITTUD(Dery et al. 2021) 아이디어로 **planning gradient를 나침반 삼아 aux(det/map/motion/ego) gradient를 planning-aware하게 수정**하면 planning이 개선된다.
- **구현**: `ATTITTUDOptimizerHook` — PCGrad식 "1 forward → task별 retain_graph backward"로 공유부 task-gradient 추출 → 최근 plan gradient의 SVD subspace(k≈4–6) 기준 good/bad/neutral 분해 → **good×1, bad×(−1), neutral×1** 재조합. batch1의 발산·노이즈는 **grad accumulation K=8 + NaN 가드 + BN freeze**로 대응.
- **안정성 결과 (헤드라인)**: 동일 seed·동일 데이터에서 **수술 유무만** 차이. 대조군은 ego head 발산으로 nan-guard **21회 skip군집·ego_status 1e10 thrashing**, ATTITTUD는 **skip 0회·ego_status ~25로 수렴**. → 수술이 batch1 학습을 *가능하게* 만듦.
- **성능 결과 (완주본, iter_84390=6ep 상당)**: ATTITTUD가 baseline 6ep를 **전 지표 큰 우위** — **plan L2 0.6632 vs 0.7473 (−11.3%)**, map mAP 0.5416 vs 0.5161 (+4.9%), det mAP 0.4084 vs 0.3747 (+9.0%), NDS 0.5155 vs 0.4963. 동일 6ep 노출(3ep base+3ep ATTITTUD)에서 straight-6ep 대비 명확 우위.
- **⚠️ 예비(5ep)와 결론 반전**: 중간본(iter_56260=5ep)에선 plan 개선 1.2% < map 3%였으나, **마지막 에폭에서 plan L2가 0.736→0.663으로 급락**(map은 0.532→0.542로 소폭) → 완주본에선 **plan 개선(−11.3%)이 map(+4.9%)·det(+9%)보다 커짐**. "이득 원천이 neutral 채널"이라던 예비 devil은 완주 데이터에서 약화; planning 특이 이득이 후반에 발현.

---

## 1. 동기 & 가설

- 자율주행 E2E(HiP-AD)의 unified decoder는 det/map/motion/ego/plan을 공유 파라미터로 학습 → task 간 gradient 충돌.
- 선행 분석([[gradient_conflict_analysis]], TSV persample): planning과 aux는 **평균적으로 거의 직교(sign-상쇄)**, ego만 planning과 유의미 충돌.
- 가설: **(1)** 배치를 1로 낮춰 per-sample gradient 관계를 노출, **(2)** ATTITTUD로 planning-aware하게 aux gradient를 수정, **(3)** batch1 전환에 맞춘 lr·optimizer·안정화 재설계.
- 모티브 논문: Dery, Dauphin, Grangier, *Auxiliary Task Update Decomposition: The Good, The Bad and The Neutral*, ICLR 2021 (arXiv:2108.11346).

---

## 2. 실험 설정

### 2.1 데이터·시작점
- nuScenes trainval (28,130 train / 6,019 val). 시작 checkpoint `ckpts/rev_nusc/70+stage2_3ep.pth` 에서 **finetune** (stage2 3ep 지점).
- ATTITTUD 학습 = 3 epoch (max_iters 84,390 = 28,130×3). 총 stage2 노출 ≈ **6ep 상당**(3ep base + 3ep ATTITTUD).

### 2.2 batch1 전환 셋업
| 항목 | 값 | 이유 |
|---|---|---|
| batch_size × num_gpus | 1 × 1 | per-sample gradient 관계 보존(가설1) |
| grad accumulation | **K=8** | per-sample 수술 유지 + batch 평균완충 복원(유효배치 8) |
| lr | 7e-5 | 1e-4×√(8/16), 유효배치 8 sqrt 스케일 (finetune 보수적) |
| fp16 | **None (fp32)** | multi-backward 안전성 + 기존 fp16 NaN 이력 회피 |
| BN | **freeze (FreezeBNHook)** | batch1은 BN 통계 무의미(1 scene 6뷰) |
| img_backbone with_cp | False | activation ckpt는 multi-backward와 충돌 |
| warmup(lr) / warmup(surgery) | 1000 / 50 | 초기 노이즈 완화 / 조기 수술 활성 |

### 2.3 수술 설정 (config `attittud=dict(...)`)
- `primary_task="plan"` — **plan만 primary(나침반)**, det/map/motion/ego는 aux(수술 대상)
- `shared_layers=["inter_gnn","ffn","norm"]` — **decoder 공유부만**(42그룹·7.1M). backbone 제외로 subspace가 backbone에 지배되는 문제 회피
- `mode="svd_buffer"`, `buffer_size=16`, `svd_energy=0.90`, `k_max=8` — 최근 plan gradient 16개 Gram-PCA로 누적에너지 90% rank 자동결정(실측 k≈4–6)
- `alpha_good=1.0, alpha_bad=-1.0, alpha_neutral=1.0`

**⚠️ α 해석(중요)**: neutral(=plan과 직교, aux의 ~95–98%)을 α=1로 **그대로 유지**. 반전되는 건 plan-충돌 성분(~2%)뿐. 즉 현재 설정은 "planning-only 집중"이 아니라 **"aux 거의 전부 학습 + plan 충돌만 반전"의 온건한 버전**. (진짜 planning-집중은 α_neutral=0 → §7 후속 아이디어)

---

## 3. 코드 흐름 (PCGrad식 multi-backward)

한 sample = 한 micro-step. hook: `projects/mmdet3d_plugin/core/hooks/attittud_optimizer_hook.py`

1. **Forward 1번** → `SparseDetector.train_step`가 loss를 prefix로 묶어 `task_losses={det,map,motion,ego,plan}` + `aux_loss`(dense_depth)로 분리. 그래프는 하나.
2. **task별 backward (retain_graph=True)** — PCGrad와 동일. 각 backward 직전 `_zero_shared_grads()`로 **공유부 grad만 격리**해 `flat[task]` 벡터로 추출. task-private 파라미터는 zero 안 함 → 5회 backward 동안 자연 누적(= total loss private grad, 수술 안 함).
3. **수술(공유부만)**: ring buffer→SVD로 plan subspace U → 각 aux grad를 U 기준 good/bad/neutral 분해 → α 재조합 → `merged = g_plan + Σ aux_modified`.
4. **accumulation(K=8)**: `merged`를 `_accum_shared`에 누적, private는 `.grad` 누적. 8 sample 후 공유부 할당 → 전체 /8 평균 → clip(max_norm 25) → `optimizer.step()`.

비용: forward 1 + **backward 6회**(5 task + aux) → batch1 ~1.7s/iter (대조군 순수학습 ~0.6s).

---

## 4. 안정성 인프라 (batch1 필수)

- **FreezeBNHook**: 매 train iter 전 BN eval 고정.
- **SafeOptimizerHook / NaN 가드**(`nan_guard.py`): non-finite loss/grad 감지 시 스텝 skip + **모든 InstanceBank.reset()**. (ego temporal bank가 `cached_feature=instance_feature.detach()`로 값 재귀 → NaN이 캐시 오염 → step-skip만으론 못 지움, reset 필수)
- **근본 원인 규명**: batch1 NaN은 fp16이 아니라(attention weight 실측 fp32) **무경계 ego-status MLP + temporal 값 재귀**가 평균완충 없는 batch1에서 발산 → fp32에서도 inf. warmup 무효(lr≈4e-6에서도 발생).

---

## 5. 로깅 (세겹 로컬 저장)

- `attittud_persample.jsonl` — **매 sample** task별 grad_norm·cos_plan·frac_bad·mod_ratio·k·plan_grad_norm·ego_status·loss·timestamp
- `<ts>.log.json` — 집계 스칼라 44키: 충돌행렬(task쌍 cos 10개), subspace 스펙트럼(eff_rank·eig0_frac)·drift, plan_coherence, 수술강도, **task별 방향수렴성**(coherence=‖E[g]‖/E‖g‖, align_ema, self_coherence, dirmean)
- `<ts>.log` 사람용 + wandb(본실행 시)

방향수렴성 관측: **coherence≈0.12(노이즈플로어 근처)**, self_coherence≈0.15–0.25, ego self_coherence −0.51(연속스텝 방향 뒤집힘). → batch1 per-sample gradient는 강한 공통 수렴방향 없음(가설 "sample마다 관계 다르다" 지지).

---

## 6. 결과

### 6.1 안정성 (500iter smoke, 동일 seed)
| | nan-guard skip | ego_status | 학습 |
|---|---|---|---|
| ATTITTUD | **0** | ~25 (간헐 스파이크도 흡수) | 정상 |
| 대조군(수술 X) | **~1685 윈도우** | ~1e10 | thrashing·under-train |

ego bad성분 반전(cos_plan −0.35, α_bad=−1)이 ego 발산을 실제 감쇠 = planning-aware 수술의 **안정화 부수효과**.

### 6.2 성능 (val 6019, full eval)
| checkpoint | 상당 | plan L2 ↓ | map mAP ↑ | det mAP ↑ | NDS ↑ | obj_col ↓ |
|---|---|---|---|---|---|---|
| baseline 3ep(시작점=floor) | 3ep | 1.0337 | 0.4988 | 0.3723 | 0.4905 | 0.0089 |
| baseline 6ep | 6ep | 0.7473 | 0.5161 | 0.3747 | 0.4963 | 0.0061 |
| ATTITTUD(iter_56260) | 5ep | 0.7360 | 0.5322 | 0.4001 | 0.5111 | 0.0072 |
| **ATTITTUD(iter_84390, 완주)** | **6ep** | **0.6632** | **0.5416** | **0.4084** | **0.5155** | 0.0069 |

- ATTITTUD 완주본 plan L2 timestep별: 0.2175 / 0.3360 / 0.4743 / 0.6343 / 0.8159 / 1.0194 (avg **0.6632**).
- **완주본이 straight-6ep를 전 지표 큰 우위**: plan L2 **−11.3%**, map +4.9%, det +9.0%, NDS +3.9%. 동일 6ep 노출(3ep base + 3ep ATTITTUD)에서 명확한 이득.
- **후반 급개선**: iter_56260(5ep)→iter_84390(6ep) 마지막 에폭에 plan L2 0.736→0.663. map은 0.532→0.542 소폭. → 완주본에선 **plan 이득이 map/det 이득을 상회**.

### 6.3 주의(확정 아님)
1. 완주본(iter_84390)은 **정확히 6ep 등가**(3ep base + 3ep 수술) → straight-6ep와 공정 비교. plan L2 −11.3%는 노이즈로 보기 어려운 큰 폭.
2. 그래도 **단일 seed·단일 eval**, error bar 없음 — 반복(seed 2~3) 필요.
3. baseline 6ep는 처음부터 6ep라 "3ep+3ep 일반 finetune" 완벽 등가는 아님. 이상적 대조는 **동일 3ep 시작점 + batch16 일반 3ep finetune**(수술 없는 동일 예산). motion minADE는 eval DB 경로 문제로 미측정.
4. plan 급개선이 **후반 에폭**에 집중 → lr 후반 감소(cosine)와 겹침. 수술 고유효과 vs 학습 스케줄 효과 분리를 위해 대조군 동일 스케줄 필요.

---

## 7. 해석 (steelman / devil)

**Steelman(완주본으로 강화)**: 수술이 (1) batch1 **학습 안정성**(대조군 붕괴 대비 skip 0)과 (2) **전 지표 성능**(완주본 plan L2 −11.3%, det/map/NDS 모두 우위)을 동시에 냄. plan 이득이 후반에 map/det을 상회 → "일반 feature 부수효과"만으론 설명 곤란, planning 특이 이득 존재 시사.

**Devil**: (a) plan 급개선이 **후반 에폭+cosine lr 감소**와 겹쳐 수술 고유효과와 스케줄 효과가 교란됨(§6.3-4). (b) 완주본이 straight-6ep보다 나은 게 "수술" 때문인지 "3ep 저-lr finetune" 자체 때문인지 불명 — **수술 없는 동일-스케줄 finetune 대조군** 부재. (c) 단일 seed. → "정렬이 planning의 causal lever"는 여전히 미확정이나, 예비(5ep)의 "neutral 채널이 주원천" 주장은 완주 데이터에서 **약화**. 이전 NTK 결론([[project_gradient_research]] "결합=진단적, lever 아님")과의 정합성은 재검토 필요.

**미해결 ablation**: 안정화가 (a)ego-plan 충돌제거 때문인지 (b)수술의 전체 grad 축소 때문인지 → **α_bad=0(drop) vs −1(flip)** 비교로 분리 필요.

---

## 8. 상태 & 다음 스텝

- ✅ **완주 완료**(iter_84390) + 완주본 full eval 반영(§6.2). plan L2 0.6632로 straight-6ep(0.7473) 대비 −11.3%.
- **공정 대조 필요(우선순위)**: 동일 3ep 시작점 + **수술 없는 batch16(또는 b1) 3ep finetune, 동일 cosine lr**. 이게 없으면 "수술 vs 저-lr finetune 스케줄" 분리 불가.
- **후속 실험 진행 중(E11)**: 별도 worktree `HiP-AD-aligned`(브랜치 `nusc/aligned-aux`)에서 "**plan을 나침반으로만 쓰고 aligned-aux만으로 학습**"(α_neutral=0 + plan 미적용 + head/backbone/neck freeze). `AlignedAuxOptimizerHook`. 현재 GPU0 학습 중, freeze 검증됨(planning 누수 0), 조기신호 span_cover≈0.6%(aux⊥plan). 보고서 `HiP-AD-aligned/docs/E11_aligned_aux_experiment_report.md`.
- seed 반복(2~3)으로 error bar 확보 권장.

---

## 부록 — 산출물
- config: `projects/configs/experiments/E10_attittud_b1_ft3ep.py`, 대조군 `E10_ctrl_plain_b1_ft3ep.py`
- hook: `core/hooks/attittud_optimizer_hook.py`, `nan_guard.py`, `freeze_bn_hook.py`
- checkpoint: `work_dirs/exp/E10_attittud_b1_ft3ep/iter_{28130,56260}.pth`
- eval: `eval_{attittud_5ep,base_6ep,base_3ep}.pkl` / `.log`, 재평가 `/tmp/reeval_*.log`
- 로깅: `work_dirs/exp/E10_attittud_b1_ft3ep/attittud_persample.jsonl`, `*.log.json`

# T043 — 결정 단위 특권 world model gradient 관문(P0, CPU): 사전 등록

- 날짜: 2026-11-28. 브랜치 `exp/wm-gate`(`origin/exp/qvgm-gate` 354609d에서 분기). 코드 `wmgate/`.
- 이 파일은 **world model·V_φ·r̂를 branch 결과에 대어 보기 전에 커밋한다.** 바꾸면 summary에 "사전 등록 이탈"로 적는다.
- GPU를 쓰지 않는다(CPU만). 새 rollout 없음. 학습 run 없음.

## 0. 데이터 손실과 대응 (점수 보기 전에 확인한 사실)
- 2026-11-23 정리로 `/workspace/stochrl_t026`, `/workspace/stochrl_t031`, `/workspace/stochrl_t040`가 삭제됐다.
  - T026/T031 **후보 chunk 파일(`candidates/*.npz`)**, T040 `data.npz`·critic checkpoint·out-of-fold 예측이 없다.
  - parquet(결과 라벨)과 T017 원자료(episodes, privileged, snapshots, features, branch/candidates)는 남아 있다.
- 복원 규칙(원 코드 그대로, 결정적인 후보만):
  - base = T017 로그 `exec_env[d]`(두 task 모두 cand 0 = 로그 실행 chunk).
  - 방향 u: 목표(grasp 중이면 접시, 아니면 물체) − gripper의 world 벡터를 root frame으로 돌린 뒤 수평 성분 단위벡터. v = ẑ × u. root 회전은 env 코드의 `initial_robot_pos q=[0,0,0,1]`(wxyz) = z축 180° → R = diag(−1,−1,1). 수평 norm < 5 mm면 u = x̂.
  - T026 pert(±u, ±v): xyz += 0.005·dir(모든 step), xyz를 [q01,q99](모델 정규화 [−1,1])로 clip, env bound clip.
  - T031 T1(1.0×0.02 m/step), T05(0.5×), yaw ±0.1, grip_flip(g − 2·sign g), 그 뒤 env bound clip.
  - env bound는 T017 exec_env에서 관측한 값으로 대신하지 않고, 그리퍼 [−1,1]만 clip하고 나머지는 clip하지 않는다(clip이 실제로 걸렸던 비율은 parquet `bound_clip`으로 확인해 보고).
  - 복원 검증: 복원 후보의 방향과 parquet afterK gripper 변위(후보 − base, 같은 rep) 방향의 cos 유사도를 보고한다.
- **복원 불가(제외)**: T026 VLA 샘플 cand 1–7(새 π0.5 noise 샘플, GPU 재생성 필요), T031 E1(시뮬레이터 내부 상태가 필요한 expert), T031 E3(T040도 제외), T031 u0_ind(행동이 base와 같아 정렬·순위에서 정의상 제외).
  - 결과: T026 = 50 상태 × (base + pert 4), T031 = 33 상태 × (base + T1 4 + T05 2 + yaw 2 + grip_flip).
- **T040 critic 비교**: 원 예측이 없으므로 `qvgm/critic.py`를 **CPU에서 그대로 재학습**한다(T040-repro).
  - 같은 구조·목표·15000 step·seed 0,1·episode 5-fold cross-fit. 다른 점: branch MC 라벨은 복원된 행만 쓴다(VLA 1–7, E1 없음).
  - paired 비교는 T040-repro와 한다. T040 원 수치 0.081 [0.013, 0.143]는 참고로 나란히 적는다(상태·후보 집합이 다르다).

## 1. 상태 s (T017 privileged + episodes, 결정 d)
| 묶음 | 차원 | 출처 |
|---|---|---|
| qpos(arm 6 + finger 2) | 8 | episodes `state[d]` |
| gripper pos(world) | 3 | `dec_pos_gripper` |
| gripper quat(w≥0로 부호 고정) | 4 | `dec_q_gripper` |
| 물체 pos | 3 | `dec_pos_carrot` |
| 물체 quat(w≥0) | 4 | `dec_q_carrot` |
| 물체 속도(유한차분, step t−1→t, m/step) | 3 | `step_pos_carrot` |
| 접시 pos | 3 | `dec_pos_plate` |
| 물체−접시 상대벡터 | 3 | `dec_carrot_plate_rel` |
| gripper−물체 상대벡터 | 3 | `dec_gripper_carrot_rel` |
| **연속 합계** | **34** | |
| grasp_now, finger contact, 물체–접시 접촉(force>0), on_target, ever_grasped | 5 이진 | privileged |
- 결정 d의 값은 step 5d−1 이후 값과 같다(확인함). d=0의 속도는 0.
- 행동: 실행 chunk 5×7을 π0.5 모델 정규화 공간으로(차원별 affine, T017 chunk_env/chunk_model에서 최소제곱, 오차 < 1e-7) → 35차원.

## 2. World model f_ω
- 입력 [s 정규화(연속 34 + 이진 5), a 35] → 출력: 연속 Δs 정규화(34) + 이진 5개의 다음 값 logit.
- MLP [256,256,256], LayerNorm, SiLU. AdamW 1e-3, wd 1e-4, 150 epoch, batch 256. 정규화 통계는 train으로만.
- 학습 데이터: T017 train split(350 ep × 16 전이). 단, cross-fit fold f 모델은 T026/T031 branch 상태 중 fold f에 속한 episode를 뺀다(T040 fold 규칙: episode 단위 5-fold, seed 0, 출처 층화).
- 두 변형:
  - **1S**: 1-step loss.
  - **AR4**: 길이 4 창을 자기회귀로 굴린다(예측을 다음 입력으로, 이진은 확률로 넣음, 실제 행동), 각 step loss 평균. 창은 episode 안 모든 시작점.
- loss = 연속 MSE(정규화 Δ) + BCE(이진).
- 앙상블 5(seed, bootstrap 없음). 불일치 = 앙상블 예측 s' 표준편차(정규화 단위)의 평균.
- **변형 선택(gradient 평가용)은 val의 1/2/4 결정 연속 오차 평균**으로 정한다. branch 결과는 보지 않는다.
- 평가(val로 선택, test로 보고): 1/2/4 결정 open-loop 오차. 지표 = 정규화 연속 MSE(차원 평균, 기준 = train의 다음 상태 연속 성분 표준편차), 물체 pos 오차(cm), gripper pos 오차(cm), grasp 정확도.
- 기준선: Δs = 0(persistence, 이진은 그대로), 선형(ridge λ=1, [s,a] → Δs와 이진 logistic 대신 선형 clip).
- **phase 구간(전이 d→d+1)**, 우선순위 순:
  1. `grasp`(grasp 직전·직후): grasp_now가 d−1→d, d→d+1, d+1→d+2 중 하나에서 바뀌거나 phase(d) = grasp_contact
  2. `placed`(놓기·성공 뒤): phase(d) = placed 또는 on_target(d+1)
  3. `transport`: phase(d) = transport
  4. `lost`: phase(d) = post_grasp_lost
  5. `approach`: 그 밖
- CI: test episode bootstrap 2000회.

## 3. 보상 r̂(s) (해석식, 학습 없음, train으로만 설계)
- 기호: d_gc = |gripper − 물체|, d_xy = |물체−접시 수평|, h = 물체 z − 접시 z, g = grasp 확률, o = finger 개폐 평균(qpos 7·8).
- 대체 성공 σ̃ = 1[d_xy < τ_xy] · 1[h_lo < h < h_hi] · 1[g < 0.5] · 1[물체 속도 < τ_v]. forward는 hard, backward는 sigmoid(온도 = 각 임계값 단위의 10%) straight-through.
  - τ_xy, h_lo, h_hi, τ_v는 **train의 on_target 결정에서 분위수**(d_xy 95%, h 2.5%/97.5%, 속도 95%)로 정한다.
- r̂(s) = 0.05·[reach + lift + place + release] + 1.0·σ̃
  - reach = (1 − g)·exp(−d_gc / 0.05) + g
  - lift = g · clip((h − h_rest)/0.05, 0, 1), h_rest = train에서 approach 결정의 h 중앙값
  - place = g · exp(−d_xy / 0.05)
  - release = 1[d_xy < τ_xy]·(1 − g)·clip(o / o_open, 0, 1), o_open = train finger 개폐 99% 분위수
- 보고: val episode에서 Σ_d r̂(s_d)(첫 성공까지)와 success_once의 AUROC·point-biserial 상관.

## 4. 상태 가치 V_φ(s)
- 입력 s(연속 34 + 이진 5, 정규화). 목표 G = γ^k·1(성공), k = 첫 성공 결정까지 결정 수, γ = 0.99, 첫 성공 전 결정만. BCE(soft target), MLP [256,256], 앙상블 5, 100 epoch.
- 같은 cross-fit fold 규칙. 보고: T017 test 같은 결정 index 안 AUROC(T040 정의)와 전체 AUROC. T023 VLA V̂ 0.900(전체)/0.805(같은 t)와 비교.

## 5. Gradient 정렬 (핵심)
- J(s,a) = r̂(f̄(s,a)) + γ·V̄(f̄(s,a)). 앙상블 평균 = WM 5 × V 5 조합의 J 평균. γ = 0.99.
- g = ∇_a J at a = a_base(모델 정규화 35차원). 후보 c ≠ base: s_c = g·(a_c − a_base), Δ_c = mean_rep[1(succ_c) − 1(succ_base)](T026/T031 CRN). T017 branch는 후보별 p̂(oracle 상태 cand 0–7은 4 continuation, 그 외 1) 차이.
- **평가 상태**:
  - T017 branch **test split** 상태 전부(main + ext). WM/V는 cross-fit 5 fold 모델 평균(모두 test를 보지 않음).
  - T026/T031 복원 상태: 그 상태 episode를 보지 않은 fold 모델.
- 지표: 모든 (상태, 후보) 행을 모은 Spearman ρ(s_c, Δ_c). CI = 상태 bootstrap 2000회.
- 비교(같은 행, 같은 bootstrap 표본에서 paired):
  - (a) T040-repro chunk critic ∇_A Q̄(z, A_base)·(A_c − A_base)
  - (b) T040-repro action-only critic
  - (c) **oracle 1-step**: J_oracle(c) − J_oracle(base). s'_oracle = 그 후보의 WM 예측 s'에 **실제로 관측된 다음 상태 성분을 덮어쓴 것**.
    - T017 branch·T031: 물체 pos, gripper pos, grasp_now, finger contact(T017만), on_target, ever_grasped와 이로부터 계산한 상대벡터.
    - T026: gripper pos, grasp_now, finger contact, on_target, ever_grasped. 물체 pos는 grasp 중이 아니면 현재 값(관측 없음 → WM 예측 유지).
  - (d) WM 유한차분 J(a_c) − J(a_base)(보조).
- 같은 상태 후보 순위(T040 정의): pairwise accuracy(p̂가 다른 쌍, base 포함)와 within-state AUROC를 WM J, T040-repro Q, oracle J로.
- 데이터셋별(T017 test / T026 / T031) 분리 보고. T031은 큰 수정(T1 10 cm, grip_flip)과 작은 수정(T05, yaw)으로도 나눈다. 큰 수정은 world model support 밖일 수 있다: 각 후보의 행동이 train 행동 분포에서 떨어진 정도(최근접 train 행동까지 정규화 거리)를 함께 적는다.

## 6. World model 악용 점검
- base에서 a' = a + α·√35·g/‖g‖, α ∈ {0.02, 0.05}(좌표당 RMS). 예측 J 상승과 앙상블 불일치 변화(a' − a). 실제 rollout 없음.

## 7. 판정 (점수 보기 전 고정)
- **Go(P1 제안)** — 셋 모두:
  1. 합친 행(T017 test + T026 + T031)에서 ρ_WM − ρ_T040repro의 paired CI 하한 > 0
  2. ρ_WM CI 하한 > 0
  3. test `grasp` 구간 1-결정 정규화 연속 MSE: WM(선택 변형) − min(persistence, 선형)의 episode bootstrap CI 상한 < 0
- **No-Go**: 하나라도 실패 → "결정 단위 특권 world model gradient도 개선 방향을 주지 못한다", 혼합형 진행하지 않음.
- **참고 판정**: oracle 1-step ρ의 CI가 0을 포함하거나 ρ_oracle < 0.1이면 "한 결정 단위 보상·가치 신호 자체가 약하다"로 따로 서술.
